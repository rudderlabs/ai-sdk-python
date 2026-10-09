# Security Reporting

Thank you in advance for helping us keep RudderStack secure!

Please report any security issues or vulnerabilities to [security@rudderstack.com](mailto:security@rudderstack.com), before proceeding to post them publicly as issues on GitHub or any other public channel like the RudderStack community Slack. These issues might also affect other users, and security vulnerabilities need to be handled quickly and sometimes privately.

We will triage the issue, contact you for further instructions and make sure to take any necessary measures as needed.

## Supported versions

We will fix security bugs in the latest minor version of `rudderstack-ai`.

| Version | Supported |
| :------ | :-------- |
| Latest 0.x minor | ✅ |
| Older versions | ❌ |

We may fix vulnerabilities in older versions depending on the severity of the issue and the age of the release, but we only commit to the latest version.

## Data handling

`rudderstack-ai` sends events only through the RudderStack client you pass to it. Prompt, response and feedback text are not sent unless you turn on content capture: globally with `configure(capture_content=True)` (prompt, response and feedback text), or for one interaction with `ai_interaction(capture_content=True)` (prompt and response text). Releases after 0.1.0 are published to PyPI from GitHub Actions with Trusted Publishing and carry build attestations; 0.1.0 was uploaded by hand and has none.
