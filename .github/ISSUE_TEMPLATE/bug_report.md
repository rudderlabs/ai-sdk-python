---
name: Bug report
about: Report a problem with rudderstack-ai
title: 'BUG: <title>'
labels: bug
assignees: []
---

**Describe the bug**
What happened, and what you expected instead.

**Integration**
OpenAI / Anthropic / LangChain (incl. LangGraph, Deep Agents) / Claude Agent SDK / manual (`ai_interaction`, `track_action`).

**Versions**
- `rudderstack-ai`:
- Provider or framework package and version (e.g. `openai==3.26.1`):
- `rudder-sdk-python`:
- Python:

**Minimal example**
The smallest code that reproduces it, including how you set up the RudderStack client and `rudderstack.ai`.

**Event payload**
The emitted event (or the missing one), with personal data removed.

**Logs**
Output with `logging.getLogger("rudderstack.ai").setLevel(logging.DEBUG)`, if relevant.
