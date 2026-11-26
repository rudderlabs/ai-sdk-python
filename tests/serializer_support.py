"""Serializer views and observer drivers shared by capture tests."""

from pydantic import BaseModel


def counting_payload():
    class Payload:
        calls = 0

        def model_dump(self, **kwargs):
            self.calls += 1
            return {"public": self.calls}

    return Payload


class Hiding:
    """A block whose app serializer shows VISIBLE where its native fields hold HIDDEN."""

    def __init__(self, shown, **native):
        self.__dict__.update(native)
        self._shown = shown

    def model_dump(self, **kwargs):
        return self._shown


def drive(observer, chunks):
    observer.started_ns = 1
    for c in chunks:
        observer.on_chunk(c)
    observer.finish(None, None)


class Choice(BaseModel):
    type: str = "function"
    function: dict[str, str] = {"name": "answer"}
