"""Easton FastAPI chat with the MLX default and an explicit research backend."""

from __future__ import annotations

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from qwen_runtime import AnswerBudgetTooSmall, PromptTooLong


ROOT = Path(__file__).resolve().parent
logger = logging.getLogger("local.chat")
UserText = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4000)]
AnswerText = Annotated[str, StringConstraints(strict=True, max_length=8000)]


def reply(*args, **kwargs):
    # Keep PyTorch out of the MLX process while retaining the original adapter seam.
    from chat import reply as handwritten_reply
    return handwritten_reply(*args, **kwargs)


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
    max_new_tokens: int = Field(default=64, ge=1, le=512, strict=True)
    do_sample: bool = Field(default=True, strict=True)


class ChatResponse(BaseModel):
    reply: str
    history: list[Turn]
    elapsed_ms: float


def default_runtime_loader():
    backend = os.environ.get("CHAT_BACKEND", "mlx").lower()
    if backend == "mlx":
        from qwen_runtime import load_qwen_runtime
        return load_qwen_runtime()
    if backend != "gpt2":
        raise ValueError("CHAT_BACKEND must be 'gpt2' or 'mlx'.")
    from gpt2.runtime import add_model_arguments, load_runtime
    parser = argparse.ArgumentParser(add_help=False)
    add_model_arguments(parser)
    args = parser.parse_args([])
    args.offline = True
    return load_runtime(args)


def create_app(runtime_loader: Callable | None = None, web_dir: str | Path | None = None) -> FastAPI:
    loader = runtime_loader or default_runtime_loader
    frontend = Path(web_dir) if web_dir is not None else ROOT / "web"

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        # Load and use MLX on one thread; never run concurrent GPU generations.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-model")
        application.state.executor = executor
        application.state.inference_lock = threading.Lock()
        application.state.active_stop = None
        try:
            application.state.runtime = await asyncio.get_running_loop().run_in_executor(executor, loader)
            logger.info("Chat model ready; one instance shared by requests.")
            yield
        finally:
            if application.state.active_stop is not None:
                application.state.active_stop.set()
            await run_in_threadpool(executor.shutdown, wait=True)
            application.state.runtime = None

    application = FastAPI(
        title="Easton Chat API",
        description="Chat locally with Easton. History is supplied per request; no sessions are stored.",
        version="2.1.0", lifespan=lifespan,
    )
    application.state.runtime = None

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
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
        runtime = get_runtime()
        if hasattr(runtime, "info"):
            return runtime.info
        model, _, device = runtime
        return {
            "status": "ready",
            "model": "GPT-2 small" if model.config.d_model == 768 and model.config.n_layers == 12 else "GPT-2",
            "device": str(device), "parameters": model.num_parameters(),
        }

    def acquire_runtime(payload):
        runtime = get_runtime()
        if isinstance(runtime, tuple) and payload.max_new_tokens > 128:
            raise HTTPException(status_code=422, detail="The handwritten backend allows at most 128 new tokens.")
        if not application.state.inference_lock.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="The model is processing another message. Please try again shortly.")
        stop = threading.Event()
        application.state.active_stop = stop
        return runtime, stop

    def release_runtime():
        application.state.active_stop = None
        application.state.inference_lock.release()

    def infer(runtime, stop, payload):
        started = time.perf_counter()
        try:
            if hasattr(runtime, "stream"):
                prepared = runtime.prepare(payload)
                result = None
                for event in runtime.stream(prepared, payload, stop):
                    if event["type"] == "done":
                        result = event
                if result is None:
                    raise RuntimeError("Generation ended without a final result.")
                answer, history = result["reply"], result["history"]
            else:
                model, tokenizer, _ = runtime
                answer, turns = reply(
                    model, tokenizer, [(turn.user, turn.assistant) for turn in payload.history],
                    payload.message, max_new_tokens=payload.max_new_tokens,
                    temperature=payload.temperature, top_k=payload.top_k, do_sample=payload.do_sample,
                )
                history = [{"user": user, "assistant": assistant} for user, assistant in turns[-32:]]
            return ChatResponse(reply=answer, history=history, elapsed_ms=round((time.perf_counter() - started) * 1000, 2))
        except PromptTooLong as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except AnswerBudgetTooSmall as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Model inference failed")
            raise HTTPException(status_code=500, detail="Generation failed. Please retry or check the server terminal.") from exc
        finally:
            release_runtime()

    @application.post("/api/chat", response_model=ChatResponse)
    async def chat(payload: ChatRequest):
        runtime, stop = acquire_runtime(payload)
        job = asyncio.get_running_loop().run_in_executor(application.state.executor, infer, runtime, stop, payload)
        try:
            return await asyncio.shield(job)
        except asyncio.CancelledError:
            stop.set()
            raise

    @application.post("/api/chat/stream")
    async def chat_stream(payload: ChatRequest):
        if not hasattr(get_runtime(), "stream"):
            raise HTTPException(status_code=400, detail="This backend uses the /api/chat endpoint.")
        runtime, stop = acquire_runtime(payload)
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def send(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        def produce():
            started = time.perf_counter()
            try:
                prepared = runtime.prepare(payload)
                send({"type": "ready"})
                completed = False
                for event in runtime.stream(prepared, payload, stop):
                    if event["type"] == "done":
                        event["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
                        completed = True
                    send(event)
                if not completed and not stop.is_set():
                    raise RuntimeError("Generation ended without a final result.")
            except PromptTooLong as exc:
                send({"type": "error", "status": 413, "detail": str(exc)})
            except AnswerBudgetTooSmall as exc:
                send({"type": "error", "status": 422, "detail": str(exc)})
            except Exception:
                logger.exception("Streaming inference failed")
                send({"type": "error", "status": 500, "detail": "Generation failed. Please retry or check the server terminal."})
            finally:
                release_runtime()
                send(None)

        loop.run_in_executor(application.state.executor, produce)
        try:
            first = await queue.get()
            if first["type"] == "error":
                raise HTTPException(status_code=first["status"], detail=first["detail"])
        except BaseException:
            stop.set()
            raise

        async def events():
            try:
                while True:
                    event = await queue.get()
                    if event is None:
                        break
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            finally:
                # Disconnects stop generation; the worker releases the lock on exit.
                stop.set()

        return StreamingResponse(events(), media_type="application/x-ndjson", headers={
            "Cache-Control": "no-store", "X-Accel-Buffering": "no",
        })

    @application.get("/", include_in_schema=False)
    async def index():
        return FileResponse(frontend / "index.html")

    application.mount("/static", StaticFiles(directory=frontend, check_dir=False), name="static")
    return application


app = create_app()
