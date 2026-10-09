# Releasing rudderstack-ai

Releases are cut from `main` by release-please. Development happens on `develop`; changes reach `main` through squash-merged pull requests, so each PR title (a Conventional Commit) is what release-please reads.

The version lives in `pyproject.toml` (`project.version`), `src/rudderstack/ai/_version.py`, the package's own entry in `uv.lock` and `.release-please-manifest.json`. release-please updates all four.

## Prerequisites (once)

- The release GitHub App is installed on this repository; its credentials come from the org-level `RELEASE_APP_CLIENT_ID` variable and `RELEASE_PRIVATE_KEY` secret. For release notifications, `SLACK_BOT_TOKEN` and `SLACK_RELEASE_CHANNEL_ID`.
- A `pypi` environment exists in the repository (Settings, Environments), restricted to `main` and tags, optionally with required reviewers.
- For publishing from CI: a trusted publisher on PyPI for `rudderstack-ai` (project settings, Publishing):

  | Field | Value |
  | --- | --- |
  | Owner | `rudderlabs` |
  | Repository | `ai-sdk-python` |
  | Workflow | `publish-pypi.yml` |
  | Environment | `pypi` |

## First release (0.1.0)

0.1.0 was uploaded to PyPI by hand: its `Publish to PyPI` run failed because no trusted publisher was configured yet, so it has no attestations. Later releases publish from CI as below.

## Every release

1. Merge changes into `main` with Conventional Commit titles.
2. release-please opens (and keeps updating) a `chore: release x.y.z` pull request with the version bump and `CHANGELOG.md`. Before 1.0, `feat` bumps the minor version and breaking changes do too (`bump-minor-pre-major`).
3. Merge the release pull request. release-please tags `vx.y.z` and publishes the GitHub release.
4. The `Publish to PyPI` workflow builds from the tag, checks that the tag matches the package version, runs the distribution checks, and publishes with Trusted Publishing (OIDC, no stored token) and attestations. Slack gets the result.
5. Verify the version on PyPI.

Each release PR starts from the previous `v*` release, so the changelog only lists what changed since.

## Authentication

The publish job needs only `id-token: write`; there is no PyPI password or API token in the repository. Building happens in a separate job without that permission.
