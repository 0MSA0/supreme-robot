"""REST API for a trained model, following OpenAI's chat completions API, so
the openai package (and other OpenAI-compatible clients) can talk to it.

    supreme-robot-api --run-name sft-chat              # http://127.0.0.1:8000/v1
    python -m supreme_robot.api --run-name medium --host 0.0.0.0 --port 8080

Endpoints:

  POST /v1/chat/completions   answer a conversation (optionally streamed)
  GET  /v1/models             the one model this server serves
  GET  /health                liveness check

Only text messages are supported (no images, tools or logprobs), and there is
no authentication: any API key is accepted. The prompt format follows the
checkpoint like in the terminal chat (see supreme_robot.chat): conversation
for models fine-tuned on conversations, instruct for models fine-tuned on
instructions (only the last message is answered), chat for base models.

Interactive documentation: http://127.0.0.1:8000/docs
"""

import argparse
import json
import threading
import time
import uuid
from typing import Literal

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from .chat import (DEFAULT_SYSTEM, MODE_FOR_FORMAT, STOPS, build_prompt_ids,
                   load_chat_model, safe_prefix)
from .config import CHECKPOINT_ROOT, default_run_name
from .generate import stream_tokens
from .instruct_data import END_OF_TEXT
from .streaming_data_loader import get_tokenizer

API_MODES = ("chat", "conversation", "instruct")


# ── request and response schemas (subset of OpenAI's) ───────────────────────

class TextPart(BaseModel):
    type: Literal["text"]
    text: str


class Message(BaseModel):
    # "developer" is OpenAI's newer name for "system"
    role: Literal["system", "developer", "user", "assistant"]
    content: str | list[TextPart] | None = None

    def text(self):
        if isinstance(self.content, list):
            return "".join(part.text for part in self.content)
        return self.content or ""


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = Field(None, ge=0, le=2)
    top_p: float | None = Field(None, gt=0, le=1)
    max_tokens: int | None = Field(None, ge=1)
    max_completion_tokens: int | None = Field(None, ge=1)
    stop: str | list[str] | None = None
    n: int = Field(1, ge=1, le=1)
    stream: bool = False
    stream_options: StreamOptions | None = None
    seed: int | None = None
    # Not in OpenAI's API (as in vLLM): sample only from the k most likely tokens
    top_k: int | None = Field(None, ge=1)


class ResponseMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class Choice(BaseModel):
    index: int = 0
    message: ResponseMessage
    finish_reason: Literal["stop", "length"]


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletion(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "supreme-robot"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


# ── generation ───────────────────────────────────────────────────────────────

class Generator:
    """The loaded model and how to prompt it. One request generates at a
    time (the lock); others wait."""

    def __init__(self, model, model_config, tokenizer, mode, model_name,
                 default_max_tokens=200, default_top_k: int | None = 50, system=None):
        self.model, self.model_config, self.tokenizer = model, model_config, tokenizer
        self.mode, self.model_name = mode, model_name
        self.default_max_tokens, self.default_top_k = default_max_tokens, default_top_k
        self.system = system
        self.created = int(time.time())
        self.lock = threading.Lock()

    @property
    def context_length(self):
        return self.model_config["context_length"]

    def prepare(self, req):
        """(prompt ids, max new tokens, stop sequences) for a request."""
        messages = [{"role": "system" if m.role == "developer" else m.role, "content": m.text()}
                    for m in req.messages]
        if messages[-1]["role"] != "user":
            raise HTTPException(400, "the last message must be from the user")
        if self.mode == "chat" and not any(m["role"] == "system" for m in messages):
            # A base model needs a hint that a conversation follows
            messages.insert(0, {"role": "system", "content": self.system or DEFAULT_SYSTEM})
        elif self.mode == "conversation" and self.system and not any(
                m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": self.system})

        requested = req.max_completion_tokens or req.max_tokens or self.default_max_tokens
        max_new = min(requested, self.context_length - 1)
        # Room for the answer, but at most half the context, so a large
        # max_tokens doesn't cut the prompt to nothing (a longer answer still
        # works: the model then sees only the newest context_length tokens)
        budget = self.context_length - min(max_new, self.context_length // 2)
        ids, _ = build_prompt_ids(messages, self.mode, self.tokenizer, budget)
        user_stops = [req.stop] if isinstance(req.stop, str) else (req.stop or [])
        stops = tuple(STOPS[self.mode]) + tuple(s for s in user_stops if s)
        return ids, max_new, stops

    def generate(self, req, ids, max_new, stops, result):
        """Yield the answer in pieces as it is generated. Afterwards result
        holds "finish_reason" ("stop": end of the answer or a stop sequence,
        "length": max tokens reached) and "usage"."""
        top_k = req.top_k or self.default_top_k
        top_k = min(top_k, self.model_config["vocab_size"]) if top_k else None
        temperature = 1.0 if req.temperature is None else req.temperature
        generated, emitted, final, finish = [], "", None, "length"
        with self.lock:
            if req.seed is not None:
                torch.manual_seed(req.seed)
            idx = torch.tensor(ids, dtype=torch.long).unsqueeze(0)
            for token in stream_tokens(self.model, idx, max_new, self.context_length,
                                       top_k=top_k, temperature=temperature, top_p=req.top_p):
                if token == END_OF_TEXT:
                    finish = "stop"
                    break
                generated.append(token)
                text = self.tokenizer.decode(generated).lstrip()
                cut = min((text.find(s) for s in stops if s in text), default=-1)
                if cut >= 0:
                    final, finish = text[:cut].rstrip(), "stop"
                    break
                # Hold back what might be the start of a stop sequence
                safe = safe_prefix(text, stops)
                if len(safe) > len(emitted):
                    yield safe[len(emitted):]
                    emitted = safe
        # The rest: what was held back, unless a stop sequence cut it off
        if final is None:
            final = self.tokenizer.decode(generated).lstrip()
        if final.startswith(emitted) and len(final) > len(emitted):
            yield final[len(emitted):]
        result["finish_reason"] = finish
        result["usage"] = {"prompt_tokens": len(ids), "completion_tokens": len(generated),
                           "total_tokens": len(ids) + len(generated)}


# ── app ──────────────────────────────────────────────────────────────────────

def create_app(generator):
    app = FastAPI(title="Supreme Robot API",
                  description="OpenAI-compatible chat completions for a Supreme Robot model.")

    def error(status, message, err_type="invalid_request_error"):
        return JSONResponse(status_code=status, content={
            "error": {"message": message, "type": err_type, "param": None, "code": None}})

    # Starlette's base class: also catches unknown URLs (404) and wrong methods
    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        return error(exc.status_code, str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        details = "; ".join(f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}"
                            for e in exc.errors())
        return error(400, details)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models", response_model=ModelList)
    def list_models():
        return ModelList(data=[ModelCard(id=generator.model_name, created=generator.created)])

    @app.get("/v1/models/{model_id}", response_model=ModelCard)
    def get_model(model_id: str):
        if model_id != generator.model_name:
            raise HTTPException(404, f"model {model_id!r} not found, this server serves "
                                     f"{generator.model_name!r}")
        return ModelCard(id=generator.model_name, created=generator.created)

    # The model field of a request is not checked: there is only one model,
    # so any name works (e.g. the "gpt-…" default of a client)
    @app.post("/v1/chat/completions", response_model=ChatCompletion)
    def chat_completions(req: ChatCompletionRequest):
        ids, max_new, stops = generator.prepare(req)
        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        result = {}
        pieces = generator.generate(req, ids, max_new, stops, result)

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)
            return StreamingResponse(
                _sse_stream(pieces, result, include_usage, completion_id, created,
                            generator.model_name),
                media_type="text/event-stream")

        content = "".join(pieces).strip()
        return ChatCompletion(
            id=completion_id, created=created, model=generator.model_name,
            choices=[Choice(message=ResponseMessage(content=content),
                            finish_reason=result["finish_reason"])],
            usage=Usage(**result["usage"]))

    return app


def _sse_stream(pieces, result, include_usage, completion_id, created, model_name):
    """Server-sent events in the format of OpenAI's streamed chat completions:
    a first chunk with the role, one chunk per piece of text, a last chunk
    with the finish reason, optionally one with the usage, then [DONE]."""
    def event(choices, **extra):
        chunk = {"id": completion_id, "object": "chat.completion.chunk", "created": created,
                 "model": model_name, "choices": choices, **extra}
        return f"data: {json.dumps(chunk)}\n\n"

    def choice(delta, finish=None):
        return [{"index": 0, "delta": delta, "finish_reason": finish}]

    yield event(choice({"role": "assistant", "content": ""}))
    for piece in pieces:
        yield event(choice({"content": piece}))
    yield event(choice({}, result["finish_reason"]))
    if include_usage:
        yield event([], usage=result["usage"])
    yield "data: [DONE]\n\n"


# ── command line ─────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="supreme-robot-api",
        description="Serve a trained model over an OpenAI-compatible REST API.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run-name", default=default_run_name(),
                   help="serve the newest checkpoint of this run (under CHECKPOINT_ROOT); "
                        "falls back to the pretrained GPT-2 weights")
    p.add_argument("--checkpoint-dir", default=None,
                   help="folder with checkpoint_v*.pth files; overrides --run-name")
    p.add_argument("--model-name", default=None,
                   help="model id shown by /v1/models; default: the run name")
    p.add_argument("--mode", choices=API_MODES, default=None,
                   help="prompt format; default: from the checkpoint, conversation or "
                        "instruct for fine-tuned models, else chat")
    p.add_argument("--system", default=None,
                   help="system prompt used when a request has none; default: none in "
                        f"conversation mode, in chat mode {DEFAULT_SYSTEM!r}")
    p.add_argument("--max-tokens", type=int, default=200,
                   help="answer length when a request doesn't set max_tokens")
    p.add_argument("--top-k", type=int, default=50,
                   help="sample only from the k most likely tokens (0: all); a "
                        "request's top_k overrides it")
    p.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 makes the server reachable from other machines")
    p.add_argument("--port", type=int, default=8000)
    return p.parse_args(argv)


def main(argv=None):
    import uvicorn

    args = parse_args(argv)
    checkpoint_dir = args.checkpoint_dir or CHECKPOINT_ROOT / args.run_name
    model, model_config, meta, source = load_chat_model(checkpoint_dir)
    mode = args.mode or MODE_FOR_FORMAT.get(meta.get("prompt_format", ""), "chat")
    model_name = args.model_name or args.run_name
    generator = Generator(model, model_config, get_tokenizer(), mode, model_name,
                          default_max_tokens=args.max_tokens,
                          default_top_k=args.top_k or None, system=args.system)
    print(f"Serving {source} as {model_name!r} ({mode} mode) on "
          f"http://{args.host}:{args.port}/v1 (docs: /docs)")
    uvicorn.run(create_app(generator), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
