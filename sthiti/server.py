"""Streamable HTTP API server for Sthiti: OpenAI-compatible chat completions (SSE streaming)
plus continual learning, forgetting, perplexity, and evaluation endpoints.

    sthiti serve Qwen/Qwen3.5-0.8B --port 8000
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Sequence, Union

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from . import __version__, core
from . import eval as E
from . import model as M


def save_checkpoint(model, tok, out: str) -> None:
    """Save next to `out` and swap it in atomically."""
    clean_out = out.rstrip("/")
    parent = os.path.dirname(os.path.abspath(clean_out))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp, old = clean_out + ".saving", clean_out + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    if os.path.exists(clean_out):
        shutil.rmtree(old, ignore_errors=True)
        os.replace(clean_out, old)
    os.replace(tmp, clean_out)
    shutil.rmtree(old, ignore_errors=True)


def _finite(x: float) -> Optional[float]:
    return None if (x is None or math.isnan(x) or math.isinf(x)) else round(float(x), 6)


def _learned_to_dict(r: core.Learned) -> Dict[str, Any]:
    return {
        "subject": r.subject,
        "question": r.question,
        "answer": r.answer,
        "written": r.written,
        "note": r.note,
        "loss_before": _finite(r.loss_before),
        "loss_after": _finite(r.loss_after),
        "switched_off": list(r.switched_off),
        "seconds": _finite(r.seconds),
        "source": r.source,
    }


def _format_messages(
    tokenizer,
    messages: Sequence[Dict[str, str]],
    *,
    enable_thinking: bool = False,
    default_system: Optional[str] = None,
) -> str:
    msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    if default_system and not any(m["role"] == "system" for m in msgs):
        msgs = [{"role": "system", "content": default_system}] + msgs

    if getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            if msgs and msgs[0]["role"] == "system":
                sys_txt = msgs[0]["content"]
                rest = msgs[1:]
                if rest and rest[0]["role"] == "user":
                    rest = [{"role": "user", "content": sys_txt + "\n\n" + rest[0]["content"]}] + rest[1:]
                else:
                    rest = [{"role": "user", "content": sys_txt}] + rest
                return tokenizer.apply_chat_template(
                    rest, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            raise

    # Fallback for tokenizers without a chat template
    parts = []
    for m in msgs:
        role = m["role"]
        if role == "system":
            parts.append(m["content"])
        elif role == "user":
            parts.append("Question: %s" % m["content"])
        else:
            parts.append("Answer: %s" % m["content"])
    parts.append("Answer:")
    return "\n\n".join(parts)


class _EventStop(StoppingCriteria):
    def __init__(self, event: threading.Event):
        self.event = event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.event.is_set()


def _truncate_stop(text: str, stops: Sequence[str]) -> tuple[str, bool]:
    earliest = None
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


# --------------------------------------------------------------------------------------------- schemas
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage] = Field(..., min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    stream: bool = False
    stop: Optional[Union[str, List[str]]] = None
    enable_thinking: bool = False


class LearnItem(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None
    subject: Optional[str] = None
    rephrasings: Optional[List[str]] = None
    text: Optional[str] = None
    source: Optional[str] = None


class LearnRequest(BaseModel):
    question: Optional[str] = None
    answer: Optional[str] = None
    subject: Optional[str] = None
    rephrasings: Optional[List[str]] = None
    text: Optional[str] = None
    source: Optional[str] = None
    items: Optional[List[LearnItem]] = None
    stream: bool = False
    save: bool = False


class ForgetRequest(BaseModel):
    subject: str
    save: bool = False


class SaveRequest(BaseModel):
    out: Optional[str] = None


class PerplexityRequest(BaseModel):
    texts: Optional[Union[str, List[str]]] = None
    n_docs: int = Field(default=50, ge=1, le=500)
    max_len: int = Field(default=256, ge=8, le=2048)
    batch_size: int = Field(default=8, ge=1, le=64)
    per_text: bool = False


class EvalItem(BaseModel):
    question: str
    answer: Optional[str] = None
    refs: Optional[List[str]] = None
    subject: Optional[str] = None


class EvalRequest(BaseModel):
    items: Optional[List[EvalItem]] = None
    run_perplexity: bool = False
    perplexity_texts: Optional[Union[str, List[str]]] = None
    n_wiki: int = Field(default=50, ge=1, le=500)
    max_len: int = Field(default=256, ge=8, le=2048)
    run_mmlu: bool = False
    n_mmlu: int = Field(default=100, ge=1, le=1000)
    system: Optional[str] = None
    max_new_tokens: int = Field(default=32, ge=1, le=512)
    batch_size: int = Field(default=16, ge=1, le=128)


# --------------------------------------------------------------------------------------------- app factory
def create_app(
    model,
    tokenizer,
    *,
    model_name: Optional[str] = None,
    save_dir: Optional[str] = None,
    system: Optional[str] = None,
    learn_options: Optional[Dict[str, Any]] = None,
) -> FastAPI:
    """Build a FastAPI application serving `model` with streaming chat, learning, perplexity, and eval."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    resolved_name = model_name or M.name_of(model)
    cfg_system = (getattr(model.config, core.KEY, None) or {}).get("system")
    default_system = system if system is not None else cfg_system
    opts = dict(learn_options or {})
    if system is not None and "system" not in opts:
        opts["system"] = system

    model_lock = threading.RLock()

    app = FastAPI(title="Sthiti Local LLM Server", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _gen_kwargs(req: ChatCompletionRequest) -> Dict[str, Any]:
        kw: Dict[str, Any] = {
            "max_new_tokens": req.max_tokens,
            "pad_token_id": tokenizer.pad_token_id,
        }
        if req.temperature > 0.0:
            kw["do_sample"] = True
            kw["temperature"] = req.temperature
            kw["top_p"] = req.top_p
        else:
            kw["do_sample"] = False
        return kw

    def _stop_list(stop: Optional[Union[str, List[str]]]) -> List[str]:
        if stop is None:
            return []
        return [stop] if isinstance(stop, str) else [s for s in stop if s]

    @app.get("/health")
    def health() -> Dict[str, Any]:
        p = next(model.parameters())
        return {
            "status": "ok",
            "version": __version__,
            "model": resolved_name,
            "device": str(p.device),
            "dtype": str(p.dtype),
            "save_dir": save_dir,
            "stats": core.stats(model),
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": resolved_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "sthiti",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest):
        prompt = _format_messages(
            tokenizer,
            [m.model_dump() for m in req.messages],
            enable_thinking=req.enable_thinking,
            default_system=default_system,
        )
        stops = _stop_list(req.stop)
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        used_model = req.model or resolved_name

        if not req.stream:
            with model_lock:
                enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                prompt_tokens = int(enc["input_ids"].shape[1])
                with torch.no_grad():
                    out = model.generate(**enc, **_gen_kwargs(req))
                new_ids = out[0, prompt_tokens:]
                completion_tokens = int(new_ids.shape[0])
                text = tokenizer.decode(new_ids, skip_special_tokens=True)

            text, hit_stop = _truncate_stop(text, stops)
            finish_reason = "stop" if (hit_stop or completion_tokens < req.max_tokens) else "length"
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": used_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            }

        def _sse_stream() -> Iterator[str]:
            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            cancel = threading.Event()
            err: List[BaseException] = []

            def _worker():
                try:
                    with model_lock:
                        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
                        kw = _gen_kwargs(req)
                        kw["streamer"] = streamer
                        kw["stopping_criteria"] = StoppingCriteriaList([_EventStop(cancel)])
                        with torch.no_grad():
                            model.generate(**enc, **kw)
                except BaseException as exc:  # pragma: no cover - surfaced to stream
                    err.append(exc)
                    streamer.end()

            thread = threading.Thread(target=_worker, daemon=True)
            thread.start()

            def _frame(delta: Dict[str, Any], finish_reason: Optional[str] = None) -> str:
                payload = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": used_model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                }
                return "data: %s\n\n" % json.dumps(payload, ensure_ascii=False)

            yield _frame({"role": "assistant", "content": ""})
            accumulated = ""
            emitted = 0
            hit_stop = False
            max_stop = max((len(s) for s in stops), default=0)

            try:
                for piece in streamer:
                    if not piece:
                        continue
                    accumulated += piece
                    if stops:
                        cut, matched = _truncate_stop(accumulated, stops)
                        if matched:
                            tail = cut[emitted:]
                            if tail:
                                yield _frame({"content": tail})
                            hit_stop = True
                            cancel.set()
                            break
                        safe_end = max(emitted, len(accumulated) - max_stop + 1)
                        if safe_end > emitted:
                            yield _frame({"content": accumulated[emitted:safe_end]})
                            emitted = safe_end
                    else:
                        yield _frame({"content": piece})
                        emitted = len(accumulated)

                if not hit_stop and stops and emitted < len(accumulated):
                    yield _frame({"content": accumulated[emitted:]})
            finally:
                cancel.set()
                thread.join(timeout=30.0)

            if err:
                yield "data: %s\n\n" % json.dumps({"error": {"message": str(err[0])}})
            else:
                yield _frame({}, finish_reason="stop")
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _sse_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/sthiti/facts")
    def get_facts() -> Dict[str, Any]:
        with model_lock:
            return {"facts": core.facts(model), "stats": core.stats(model)}

    @app.get("/v1/sthiti/stats")
    def get_stats() -> Dict[str, Any]:
        with model_lock:
            return core.stats(model)

    @app.post("/v1/sthiti/learn")
    def learn_endpoint(req: LearnRequest):
        if req.items is not None:
            raw_items = [it.model_dump(exclude_none=True) for it in req.items]
        else:
            single = req.model_dump(include={"question", "answer", "subject", "rephrasings", "text", "source"}, exclude_none=True)
            raw_items = [single] if single else []

        if not raw_items:
            raise HTTPException(status_code=400, detail="provide question+answer, text, or items")

        if not req.stream:
            learned_all = []
            try:
                with model_lock:
                    for item in raw_items:
                        learned_all.extend(_learned_to_dict(r) for r in core.learn(model, tokenizer, item, **opts))
                    if req.save and save_dir:
                        save_checkpoint(model, tokenizer, save_dir)
                    st = core.stats(model)
            except (ValueError, KeyError, TypeError) as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            return {"learned": learned_all, "stats": st, "saved": bool(req.save and save_dir)}

        def _learn_stream() -> Iterator[str]:
            total = len(raw_items)
            with model_lock:
                for idx, item in enumerate(raw_items):
                    try:
                        res = [_learned_to_dict(r) for r in core.learn(model, tokenizer, item, **opts)]
                        event = {"index": idx, "total": total, "learned": res, "stats": core.stats(model)}
                    except (ValueError, KeyError, TypeError) as exc:
                        event = {"index": idx, "total": total, "error": str(exc)}
                    yield "data: %s\n\n" % json.dumps(event, ensure_ascii=False)
                if req.save and save_dir:
                    save_checkpoint(model, tokenizer, save_dir)
                    yield "data: %s\n\n" % json.dumps({"saved": True, "save_dir": save_dir})
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _learn_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/sthiti/forget")
    def forget_post(req: ForgetRequest) -> Dict[str, Any]:
        with model_lock:
            ok = core.forget(model, tokenizer, req.subject)
            if ok and req.save and save_dir:
                save_checkpoint(model, tokenizer, save_dir)
            return {"subject": req.subject, "forgotten": ok, "stats": core.stats(model)}

    @app.delete("/v1/sthiti/facts/{subject:path}")
    def forget_delete(subject: str, save: bool = False) -> Dict[str, Any]:
        with model_lock:
            ok = core.forget(model, tokenizer, subject)
            if ok and save and save_dir:
                save_checkpoint(model, tokenizer, save_dir)
            return {"subject": subject, "forgotten": ok, "stats": core.stats(model)}

    @app.post("/v1/sthiti/save")
    def save_endpoint(req: SaveRequest = SaveRequest()) -> Dict[str, Any]:
        target = req.out or save_dir
        if not target:
            raise HTTPException(status_code=400, detail="no save path configured; pass 'out' or start server with --save-dir")
        with model_lock:
            save_checkpoint(model, tokenizer, target)
            return {"saved": True, "path": target, "stats": core.stats(model)}

    @app.post("/v1/sthiti/perplexity")
    def perplexity_endpoint(req: PerplexityRequest) -> Dict[str, Any]:
        try:
            with model_lock:
                return E.perplexity(
                    model,
                    tokenizer,
                    texts=req.texts,
                    n_docs=req.n_docs,
                    max_len=req.max_len,
                    batch_size=req.batch_size,
                    per_text=req.per_text,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/v1/sthiti/eval")
    def eval_endpoint(req: EvalRequest) -> Dict[str, Any]:
        items = [it.model_dump(exclude_none=True) for it in req.items] if req.items is not None else None
        try:
            with model_lock:
                return E.evaluate(
                    model,
                    tokenizer,
                    items=items,
                    run_perplexity=req.run_perplexity,
                    perplexity_texts=req.perplexity_texts,
                    n_wiki=req.n_wiki,
                    max_len=req.max_len,
                    run_mmlu=req.run_mmlu,
                    n_mmlu=req.n_mmlu,
                    system=req.system,
                    max_new_tokens=req.max_new_tokens,
                    batch_size=req.batch_size,
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app


def serve(
    model_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    device: Optional[str] = None,
    save_dir: Optional[str] = None,
    system: Optional[str] = None,
) -> None:
    """Load a model and run uvicorn serving the Sthiti HTTP API."""
    import uvicorn

    model, tok, name = M.load(model_path, device=device)
    app = create_app(model, tok, model_name=name, save_dir=save_dir, system=system)
    uvicorn.run(app, host=host, port=port)
