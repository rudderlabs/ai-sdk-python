"""Resource naming must not backtrack over client-controlled URIs."""

import subprocess
import sys
import textwrap

import pytest

from rudderstack.ai import mcp as rmcp


@pytest.mark.parametrize("length", [800, 5_000])
def test_adversarial_resource_uri_finishes_quickly(length):
    # Isolate the old regex so a regression cannot hang the test runner.
    code = textwrap.dedent("""
        import asyncio
        import sys
        from time import perf_counter
        from rudderstack.ai.mcp import _Listing
        from rudderstack.ai.mcp import _parse_template

        async def fetch(method, name, key):
            if key == "resources":
                return [{"uri": "config://app", "name": "app_config"}]
            return [{"uriTemplate": t} for t in (
                "users://{id}/profile",
                "reports://{year}{month}{day}{hour}.json",
                "reports://{year}-{month}-{day}-{hour}.json",
                "destinations://{id}/runs/{run}",
            )]

        async def check():
            listing = _Listing()
            assert await listing.resource_name(fetch, "config://app") == "app_config"
            uri = "reports://" + "a" * (int(sys.argv[1]) - len("reports://"))
            started = perf_counter()
            assert await listing.resource_name(fetch, uri) == "unknown"
            elapsed = perf_counter() - started
            print(f"{len(uri)} characters: {elapsed:.6f}s", flush=True)
            assert elapsed < 0.2
            # A matching suffix forces the scanner to check every placeholder;
            # repeated delimiters and a trailing slash must still fail quickly.
            length = int(sys.argv[1])
            body_length = length - len("reports://") - len("/.json")
            uri = "reports://" + ("a-" * length)[:body_length] + "/.json"
            started = perf_counter()
            assert await listing.resource_name(fetch, uri) == "unknown"
            assert perf_counter() - started < 0.2
            assert await listing.resource_name(fetch, "users://42/profile") == "users://{id}/profile"
            template = "reports://{year}{month}{day}{hour}.json"
            expected = template if _parse_template(template) is not None else "unknown"
            assert await listing.resource_name(fetch, "reports://2026121109.json") == expected

        asyncio.run(check())
    """)
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, str(length)], capture_output=True, text=True, timeout=3
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"matching a {length}-character URI exceeded 3 seconds")
    assert result.returncode == 0, result.stdout + result.stderr
    print(result.stdout, end="")


@pytest.mark.parametrize(
    ("template", "uri", "matched"),
    [
        ("plain://x", "plain://x", True),
        ("plain://x", "plain://xy", False),
        ("destinations://{id}", "destinations://42", True),
        ("destinations://{id}", "destinations://", False),
        ("a/{x}/b/{y}/c", "a/1/b/2/c", True),
        ("a/{x}/b/{y}/c", "a//b/2/c", False),
        ("ab{x}ba", "aba", False),
        ("a/{x}/b/{y}/c", "a/1/b/b/2/c", False),
        ("a/{x}-{y}-{z}/end", "a/1-2-3-4/end", True),
        ("a/{x}-{y}-{z}/end", "a/1--3/end", False),
        ("memo://{id}.json", "memo://42Xjson", False),
        ("reports://{year}{month}{day}.json", "reports://123.json", True),
        ("reports://{year}{month}{day}.json", "reports://12.json", False),
        ("memo://{id}", "memo://café", True),
    ],
)
def test_existing_template_matches(monkeypatch, template, uri, matched):
    # Exercise the 1.x fallback even when the default environment has MCP 2.x.
    monkeypatch.setitem(sys.modules, "mcp.shared.uri_template", None)
    listing = rmcp._Listing()
    listing._templates[template] = rmcp._parse_template(template)
    assert listing._match(uri) == (template if matched else None)


def test_static_resource_takes_precedence():
    listing = rmcp._Listing()
    listing._resources["memo://42"] = "specific_memo"
    listing._templates["memo://{id}"] = rmcp._parse_template("memo://{id}")
    assert listing._match("memo://42") == "specific_memo"


def test_first_matching_template_wins():
    listing = rmcp._Listing()
    for template in ("memo://{id}", "memo://{name}"):
        listing._templates[template] = rmcp._parse_template(template)
    assert listing._match("memo://42") == "memo://{id}"


@pytest.mark.parametrize("uri", ["memo://a/b", "memo://", "memo://a\nb", "memo://a%2Fb"])
def test_v1_path_segment_semantics(monkeypatch, uri):
    monkeypatch.setitem(sys.modules, "mcp.shared.uri_template", None)
    parsed = rmcp._parse_template("memo://{id}")
    assert (parsed.match(uri) is not None) == (bool(uri[7:]) and "/" not in uri[7:])


@pytest.mark.parametrize("template", ["a/{}/b", "a/{bad-name}", "a/{id}/{id}", "a/{id", "a/id}"])
def test_v1_invalid_templates_are_ignored(monkeypatch, template):
    monkeypatch.setitem(sys.modules, "mcp.shared.uri_template", None)
    assert rmcp._parse_template(template) is None


def test_v2_rfc6570_matching():
    pytest.importorskip("mcp.shared.uri_template")
    listing = rmcp._Listing()
    for template in ("file:///{+path}", "destinations://{id}/runs{?page}"):
        listing._templates[template] = rmcp._parse_template(template)
    assert listing._match("file:///a/b.c") == "file:///{+path}"
    assert listing._match("destinations://d1/runs?page=2") == "destinations://{id}/runs{?page}"
    assert rmcp._parse_template("a/{x}{y}") is None
