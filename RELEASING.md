# Releasing rudderstack-ai

Releases are cut from `main`. Development happens on `develop` until the first release; after that, changes reach `main` through pull requests with Conventional Commit titles.

The version lives in three places that must agree: `pyproject.toml` (`project.version`), `src/rudderstack/ai/_version.py` and `.release-please-manifest.json`. release-please keeps them (and the package's entry in `uv.lock`) in sync after the first release.

## First release (manual, 0.1.0)

The first upload is done by hand, because PyPI Trusted Publishing for a new project is set up after the project exists (or as a pending publisher).

1. Merge `develop` into `main` and check out `main`. Confirm the version is `0.1.0` in all three places and CI is green.
2. Build and check the distributions:

   ```sh
   uv build --no-sources --package rudderstack-ai
   ./scripts/check-dist.sh
   ```

3. Upload with a PyPI API token from an account that will own the project:

   ```sh
   UV_PUBLISH_TOKEN=pypi-... uv publish dist/*
   ```

   Verify the page at <https://pypi.org/project/rudderstack-ai/> and install it in a clean environment:

   ```sh
   uv run --no-project --with rudderstack-ai==0.1.0 --with rudder-sdk-python \
     python -c "import rudderstack.ai, rudderstack.analytics; print(rudderstack.ai.__version__)"
   ```

4. Tag the released commit and create the GitHub release, so release-please can find it:

   ```sh
   git tag v0.1.0
   git push origin v0.1.0
   gh release create v0.1.0 --title v0.1.0 --notes "Initial release."
   ```

   Publishing the release starts the `Publish to PyPI` workflow; it sees that 0.1.0 is already on PyPI and skips the upload.

5. Set up automated publishing:
   - On PyPI, add a trusted publisher to `rudderstack-ai` (Manage project, Publishing):

     | Field | Value |
     | --- | --- |
     | Owner | `rudderlabs` |
     | Repository | `ai-sdk-python` |
     | Workflow | `publish-pypi.yml` |
     | Environment | `pypi` |

   - In the GitHub repository, create the `pypi` environment (Settings, Environments). Restrict it to `main` and tags, and add required reviewers if you want a manual gate.
   - Delete the API token used for the first upload, or scope it to this project.
   - Make sure the repository can use the release GitHub App (`RELEASE_APP_CLIENT_ID` variable and `RELEASE_PRIVATE_KEY` secret, as in the other SDK repositories) and, for release notifications, `SLACK_BOT_TOKEN` and `SLACK_RELEASE_CHANNEL_ID`.

## Every release after that

1. Merge changes into `main` with Conventional Commit titles.
2. release-please opens (and keeps updating) a `chore: release x.y.z` pull request with the version bump and `CHANGELOG.md`. Before 1.0, `feat` bumps the minor version and breaking changes do too (`bump-minor-pre-major`).
3. Merge the release pull request. release-please tags `vx.y.z` and publishes the GitHub release.
4. The `Publish to PyPI` workflow builds from the tag, checks that the tag matches the package version, runs the distribution checks, and publishes with Trusted Publishing (OIDC, no stored token) and attestations. Slack gets the result.
5. Verify the version on PyPI.

release-please continues from the manually released version: the manifest says `0.1.0` and the `v0.1.0` release marks where the next changelog starts.

## Authentication

The publish job needs only `id-token: write`; there is no PyPI password or API token in the repository. Building happens in a separate job without that permission.
