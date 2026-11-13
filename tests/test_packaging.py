"""Package shape: implicit namespace shared with rudder-sdk-python, typed, versioned."""

import importlib.metadata
import pathlib
import shutil
import subprocess
import tomllib
import zipfile

import pytest
import rudderstack.analytics

import rudderstack
import rudderstack.ai

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_rudderstack_is_an_implicit_namespace_shared_with_the_core_sdk():
    assert getattr(rudderstack, "__file__", None) is None  # no rudderstack/__init__.py anywhere
    portions = {pathlib.Path(p).resolve() for p in rudderstack.__path__}
    assert pathlib.Path(rudderstack.ai.__file__).resolve().parent.parent in portions
    assert pathlib.Path(rudderstack.analytics.__file__).resolve().parent.parent in portions
    assert not (ROOT / "src" / "rudderstack" / "__init__.py").exists()


def test_typed_marker_ships_in_the_built_wheel(tmp_path):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("needs uv to build the wheel")
    build = [uv, "build", "--no-sources", "--package", "rudderstack-ai", "--wheel", "-o", str(tmp_path)]
    subprocess.run(build, cwd=ROOT, check=True, capture_output=True)
    [wheel] = tmp_path.glob("rudderstack_ai-*.whl")
    with zipfile.ZipFile(wheel) as built:
        assert "rudderstack/ai/py.typed" in built.namelist()


def test_versions_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert rudderstack.ai.__version__ == project["version"] == importlib.metadata.version("rudderstack-ai")


def test_public_api():
    assert set(rudderstack.ai.__all__) >= {
        "configure",
        "mask_text",
        "register_price",
        "ai_context",
        "ai_interaction",
        "start_interaction",
        "track_action",
    }


def test_tracing_public_api():
    pytest.importorskip("opentelemetry.sdk", reason="needs the tracing extra")
    import rudderstack.ai.tracing as tracing

    assert {
        "register_tracing",
        "create_span_processor",
        "RudderStackSpanExporter",
        "RudderStackSpanProcessor",
        "TracingHandle",
    } <= set(tracing.__all__)
    for name in tracing.__all__:
        assert hasattr(tracing, name), name
    assert tracing.__version__ == rudderstack.ai.__version__
    assert tracing.AnalyticsClient is rudderstack.ai.AnalyticsClient
