"""FastAPI adapter; reuse handwritten GPT-2 without loading 124M parameters on import."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from chat import reply
from gpt2.runtime import ROOT, add_model_arguments, load_runtime


logger = logging.getLogger("gpt2.web")
UserText = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4000)]
AnswerText = Annotated[str, StringConstraints(strict=True, max_length=8000)]


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user: UserText
    assistant: AnswerText


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: UserText
    history: list[Turn] = Field(default_factory=list, max_length=32)
    temperature: float = Field(default=.8, ge=0, le=2, allow_inf_nan=False, strict=True)
    top_k: int = Field(default=50, ge=0, le=50257, strict=True)
    max_new_tokens: int = Field(default=64, ge=1, le=128, strict=True)
    do_sample: bool = Field(default=True, strict=True)


class ChatResponse(BaseModel):
    reply: str
    history: list[Turn]
    elapsed_ms: float


def default_runtime_loader():
    parser = argparse.ArgumentParser(add_help=False)
    add_model_arguments(parser)
    args = parser.parse_args([])
    # The default uvicorn entry point uses local files only to avoid unexpected downloads.
    args.offline = True
    return load_runtime(args)


def create_app(runtime_loader: Callable | None = None, web_dir: str | Path | None = None) -> FastAPI:
    loader = runtime_loader or default_runtime_loader
    frontend = Path(web_dir) if web_dir is not None else ROOT / "web"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info("Loading handwritten GPT-2 and tokenizer…")
        application.state.runtime = await run_in_threadpool(loader)
        application.state.inference_lock = threading.Lock()
        logger.info("GPT-2 ready; one model instance shared by requests.")
        try:
            yield
        finally:
            application.state.runtime = None

    application = FastAPI(
        title="Handwritten GPT-2 Chat API",
        description="Run your handwritten GPT-2 through FastAPI. Conversation history is sent with each request; no sessions are stored on the server.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.runtime = None

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        # Exclude raw input/ctx so NaN and Infinity errors still produce valid JSON 422 responses.
        return JSONResponse(status_code=422, content={"detail": [
            {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]})

    def get_runtime():
        runtime = application.state.runtime
        if runtime is None:
            raise HTTPException(status_code=503, detail="The model is not ready yet. Please try again shortly.")
        return runtime

    @application.get("/api/health")
    async def health():
        model, _, device = get_runtime()
        return {
            "status": "ready",
            "model": "GPT-2 small" if model.config.d_model == 768 and model.config.n_layers == 12 else "GPT-2",
            "device": str(device),
            "parameters": model.num_parameters(),
        }

    def infer(payload: ChatRequest):
        model, tokenizer, _ = get_runtime()
        # Serialize inference because generation changes model mode and uses shared RNG state.
        lock = application.state.inference_lock
        if not lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="The model is processing another message. Please try again shortly.")
        started = time.perf_counter()
        try:
            answer, history = reply(
                model, tokenizer,
                [(turn.user, turn.assistant) for turn in payload.history],
                payload.message,
                max_new_tokens=payload.max_new_tokens,
                temperature=payload.temperature,
                top_k=payload.top_k,
                do_sample=payload.do_sample,
            )
            return ChatResponse(
                reply=answer,
                history=[Turn(user=user, assistant=assistant) for user, assistant in history[-32:]],
                elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("GPT-2 inference failed")
            raise HTTPException(status_code=500, detail="Generation failed. Please retry or check the server terminal.") from exc
        finally:
            lock.release()

    @application.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest):
        # Run blocking PyTorch work in a thread so health checks remain responsive.
        return await run_in_threadpool(infer, payload)

    @application.get("/", include_in_schema=False)
    async def index():
        return FileResponse(frontend / "index.html")

    application.mount("/static", StaticFiles(directory=frontend, check_dir=False), name="static")
    return application


# Supports .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000.
app = create_app()
