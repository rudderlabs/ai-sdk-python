"""Independent scoped verification probes; no production changes."""

import asyncio
import gc
import json
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

import rudderstack.ai as ai
from rudderstack.ai.langchain import RudderStackCallbackHandler
from test_join_framework_runs import _saved_config


@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("collect_before_restore", [False, True])
@pytest.mark.parametrize("repause", [False, True])
@pytest.mark.parametrize("kind", ["chat", "stream", "tool"])
def test_saved_callbacks_restore_after_collection(
    analytics, emit_spans, collect_before_restore, repause, kind
):
    ai.configure(emit_spans=emit_spans, emit_llm_calls=True, tool_breakdown=True)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2)
    current = ai.start_interaction(user_id="owner", conversation_id="c")
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(_saved_config, RudderStackCallbackHandler(), current).result()

    @tool
    def echo(text: str) -> str:
        """Echo the text."""
        return text

    observed = []
    for cycle in range(3):
        snapshot = json.loads(json.dumps(current.pause()))
        ref = weakref.ref(current)
        if collect_before_restore:
            del current
            gc.collect()
            assert ref() is None
        current = ai.start_interaction(resume=snapshot)
        gc.collect()
        assert ref() is None
        if repause:
            current.pause()
        model = GenericFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="done",
                        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                        response_metadata={"model_name": "gpt-test", "id": f"call-{cycle}"},
                    )
                ]
            )
        )
        if kind == "tool":
            assert echo.invoke({"text": "late"}, config) == "late"
        elif kind == "stream":
            assert "".join(chunk.content for chunk in model.stream("late", config)) == "done"
        else:
            assert model.invoke("late", config).content == "done"
        current.pause()
        segment = analytics.named("ai_response_received")[-1]["properties"]
        observed.append(segment["tool_call_count" if kind == "tool" else "llm_call_count"])
    current.end()
    assert observed == [1, 1, 1], observed


@pytest.mark.parametrize("async_callbacks", [False, True])
@pytest.mark.parametrize("kind", ["chat", "llm"])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("timing", ["before_json", "after_json", "after_restore", "resume"])
@pytest.mark.parametrize("emit_spans", [False, True])
@pytest.mark.parametrize("repause", [False, True])
async def test_saved_callback_managers_keep_usage(
    analytics, async_callbacks, kind, streamed, timing, emit_spans, repause
):
    """Both LangChain dispatchers use the saved handler binding through three continuations."""
    import inspect

    from langchain_core.callbacks.manager import AsyncCallbackManager
    from langchain_core.messages import HumanMessage
    from langchain_core.outputs import ChatGeneration, Generation, GenerationChunk, LLMResult

    ai.configure(emit_spans=emit_spans, emit_llm_calls=True)
    ai.register_price("gpt-test", input_per_mtok=1, output_per_mtok=2)
    current = ai.start_interaction(user_id="owner")
    with ThreadPoolExecutor(max_workers=1) as pool:
        config = pool.submit(_saved_config, RudderStackCallbackHandler(), current).result()
    manager = config["callbacks"]
    if async_callbacks:
        manager = AsyncCallbackManager(
            handlers=manager.handlers,
            inheritable_handlers=manager.inheritable_handlers,
            parent_run_id=manager.parent_run_id,
        )

    async def dispatch(method, *args, **kwargs):
        value = method(*args, **kwargs)
        return await value if inspect.isawaitable(value) else value

    for cycle in range(3):
        raw_snapshot = current.pause()
        ref = weakref.ref(current)
        if timing == "before_json":
            del current
            gc.collect()
            assert ref() is None
        snapshot = json.loads(json.dumps(raw_snapshot))
        if timing == "after_json":
            del current
            gc.collect()
            assert ref() is None
        if timing == "resume":
            current.resume()
        else:
            current = ai.start_interaction(resume=snapshot)
            gc.collect()
            assert ref() is None
        if repause:
            current.pause()

        async def emit_call():
            manager.metadata = {"ls_provider": "openai", "ls_model_name": "gpt-test"}
            if kind == "chat":
                runs = await dispatch(manager.on_chat_model_start, {}, [[HumanMessage(content="late")]])
                generation = ChatGeneration(
                    message=AIMessage(
                        content="done",
                        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
                    )
                )
                result = LLMResult(generations=[[generation]])
            else:
                runs = await dispatch(manager.on_llm_start, {}, ["late"])
                result = LLMResult(
                    generations=[[Generation(text="done")]],
                    llm_output={
                        "token_usage": {"prompt_tokens": 10, "completion_tokens": 2},
                        "model_name": "gpt-test",
                    },
                )
            [run] = runs
            if streamed:
                await dispatch(run.on_llm_new_token, "done", chunk=GenerationChunk(text="done"))
            await dispatch(run.on_llm_end, result)

        await asyncio.create_task(emit_call())
        await asyncio.sleep(0)
        current.pause()
        segment = analytics.named("ai_response_received")[-1]["properties"]
        assert segment["llm_call_count"] == 1, (cycle, segment)
        assert segment["total_input_tokens"] == 10 and segment["total_output_tokens"] == 2
        assert segment["total_cost_usd"] == pytest.approx(0.000014)
    current.end()
    assert len(analytics.named("ai_llm_response_received")) == 3
