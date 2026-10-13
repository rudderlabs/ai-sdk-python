"""LangChain + OpenInference instrumentation, exported to RudderStack."""

import os

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from openinference.instrumentation import using_attributes
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.sdk.resources import Resource
from rudderstack.analytics import Client

from rudderstack.ai.tracing import register_tracing

load_dotenv()

analytics = Client(os.environ["RUDDERSTACK_WRITE_KEY"], host=os.environ["RUDDERSTACK_DATA_PLANE_URL"])
tracing = register_tracing(
    analytics, resource=Resource.create({"service.name": "langchain-openinference-example"})
)
LangChainInstrumentor().instrument(tracer_provider=tracing.tracer_provider)


def main() -> None:
    prompt = ChatPromptTemplate.from_messages(
        [("system", "You answer geography questions in one sentence."), ("user", "{question}")]
    )
    llm = ChatOpenAI(model=os.environ.get("OPENAI_MODEL") or "gpt-5-mini")
    chain = prompt | llm | StrOutputParser()
    # OpenInference puts user.id and session.id on every span; the exporter maps them to
    # userId and anonymousId.
    with using_attributes(user_id="user-42", session_id="session-7"):
        print(chain.invoke({"question": "What is the capital of France?"}))


if __name__ == "__main__":
    try:
        main()
    finally:
        tracing.shutdown()
        analytics.shutdown()
