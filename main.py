"""Entrypoint for Agent Manager's build: run command ``python main.py`` (port 8000)."""

from __future__ import annotations

import os

import uvicorn

from app import app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
