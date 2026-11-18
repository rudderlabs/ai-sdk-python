# Callback audit

Interaction state publication must finish before application code runs. Pausing keeps its
in-progress guard active through finalization, redaction, tool events and delivery. Calls
accepted during finalization belong to the closing segment; calls accepted during delivery
belong to the next segment. Each accepted call is emitted and counted once.

| Callback family | Python |
| --- | --- |
| Error handlers | Notice detached under `_lock`, reported outside it |
| Redactors | Prompt/response masking outside `_lock` |
| Adapter finalizers | Streams detached under `_lock`, finalized outside it |
| Tool filters/properties | Fired flag set under `_lock`, hooks outside it |
| Transport/delivery/flush | Prompt detached before `_send`; `track` and flush outside `_lock` |
| Classifier/evaluator | Turn copied, work scheduled after response publication |
| JSON serialization hooks | Event encoding outside `_lock` |
| Identity/trace/disconnect/error classification | Startup/request state or outside `_lock` |
| Credit/pricing | Callable pricing hooks run outside `_lock` |

Regression matrices in the pause tests exercise Pause, End and RecordCall in each callable
family above that runs on an existing interaction, including separate call/tool cap notices.
Python uses a second thread to detect an RLock held by the callback's caller. Background hooks verify the ended interaction stays ended,
rejects new calls, retains prior usage and emits one classification or evaluation.

The fixed schemas and SPEC_VERSION are unchanged in this round.
