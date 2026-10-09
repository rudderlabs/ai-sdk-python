# Releasing rudderstack-ai

Releases are cut from `main` by release-please. Development happens on `develop`; changes reach `main` through squash-merged pull requests, so each PR title (a Conventional Commit) is what release-please reads.

The version lives in `pyproject.toml` (`project.version`), `src/rudderstack/ai/_version.py`, the package's own entry in `uv.lock` and `.release-please-manifest.json`. release-please updates all four. Before the first release they are `0.0.0`.

## Prerequisites (once)

- The release GitHub App is installed on this repository; its credentials come from the org-level `RELEASE_APP_CLIENT_ID` variable and `RELEASE_PRIVATE_KEY` secret. For release notifications, `SLACK_BOT_TOKEN` and `SLACK_RELEASE_CHANNEL_ID`.
- A `pypi` environment exists in the repository (Settings, Environments), restricted to `main` and tags, optionally with required reviewers.
- For publishing from CI: a (pending) trusted publisher on PyPI for `rudderstack-ai`:

  | Field | Value |
  | --- | --- |
  | Owner | `rudderlabs` |
  | Repository | `ai-sdk-python` |
  | Workflow | `publish-pypi.yml` |
  | Environment | `pypi` |

## First release (0.1.0)

1. Open a pull request `develop` → `main` titled `feat: initial release of rudderstack-ai` and squash-merge it. release-please reads only the squashed commit, so the 0.1.0 changelog has a single "initial release" entry.
2. release-please opens `chore: release 0.1.0` (from `0.0.0`, `feat` commits bump the minor version before 1.0). Review the version and `CHANGELOG.md`, then merge it. release-please tags `v0.1.0` and publishes the GitHub release.
3. Publishing the release starts the `Publish to PyPI` workflow. Choose one way to publish, not both:
   - **From CI (recommended):** with the pending trusted publisher configured, the workflow builds from the tag and publishes 0.1.0 with attestations. Nothing else to do.
   - **From your machine:** publish *before* the workflow's publish job runs (or approve it only afterwards, if the `pypi` environment has reviewers). The workflow checks PyPI first and skips the upload when 0.1.0 already exists; if both race, the second upload is rejected by PyPI and the job fails harmlessly.

     ```sh
     git fetch --tags
     git checkout v0.1.0
     uv build --no-sources --package rudderstack-ai
     ./scripts/check-dist.sh
     UV_PUBLISH_TOKEN=pypi-... uv publish dist/*
     ```

     Afterwards, add the trusted publisher above and delete the API token (or scope it to this project).
4. Verify <https://pypi.org/project/rudderstack-ai/> and install it in a clean environment:

   ```sh
   uv run --no-project --with rudderstack-ai==0.1.0 --with rudder-sdk-python \
     python -c "import rudderstack.ai, rudderstack.analytics; print(rudderstack.ai.__version__)"
   ```

## Every release after that

1. Merge changes into `main` with Conventional Commit titles.
2. release-please opens (and keeps updating) a `chore: release x.y.z` pull request with the version bump and `CHANGELOG.md`. Before 1.0, `feat` bumps the minor version and breaking changes do too (`bump-minor-pre-major`).
3. Merge the release pull request. release-please tags `vx.y.z` and publishes the GitHub release.
4. The `Publish to PyPI` workflow builds from the tag, checks that the tag matches the package version, runs the distribution checks, and publishes with Trusted Publishing (OIDC, no stored token) and attestations. Slack gets the result.
5. Verify the version on PyPI.

Each release PR starts from the previous `v*` release, so the changelog only lists what changed since.

## Authentication

The publish job needs only `id-token: write`; there is no PyPI password or API token in the repository. Building happens in a separate job without that permission.
