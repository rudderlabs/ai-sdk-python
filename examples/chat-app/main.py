"""Start the chat app: ``uv run main.py``, then open http://localhost:3000 (or $PORT)."""

import os

import uvicorn

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=int(os.getenv("PORT", "3000")))
