"""The `sthiti` command: learn a stream of JSON lines into a model, evaluate it, or serve it over HTTP.

    sthiti learn Qwen/Qwen3.5-0.8B --out ./with-facts < facts.jsonl    # {"question": ..., "answer": ...} per line
    sthiti learn ./with-facts --file more.jsonl                        # keep learning; rerun the same to resume
    sthiti ask        ./with-facts "Where was Lotte Tarraen born?"
    sthiti facts      ./with-facts
    sthiti forget     ./with-facts "Lotte Tarraen"
    sthiti perplexity Qwen/Qwen3.5-0.8B --n-docs 50
    sthiti eval       ./with-facts --perplexity
    sthiti serve      Qwen/Qwen3.5-0.8B --port 8000
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import List, Optional


def _load(path: str, device: Optional[str] = None):
    from . import model as M

    model, tok, _ = M.load(path, device=device)
    return model, tok


def _save(model, tok, out: str) -> None:
    """Save next to `out` and swap it in, so an interrupted save never leaves a half-written checkpoint."""
    tmp, old = out.rstrip("/") + ".saving", out.rstrip("/") + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    if os.path.exists(out):
        shutil.rmtree(old, ignore_errors=True)
        os.replace(out, old)
    os.replace(tmp, out)
    shutil.rmtree(old, ignore_errors=True)


def _lines(path: Optional[str]):
    fh = open(path, encoding="utf-8") if path else sys.stdin
    try:
        for line in fh:
            if line.strip():
                yield line
    finally:
        if path:
            fh.close()


def main(argv: Optional[List[str]] = None) -> None:
    from . import __version__

    ap = argparse.ArgumentParser(prog="sthiti", description="Teach a model facts one at a time, in its own weights.")
    ap.add_argument("--version", action="version", version="sthiti %s" % __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("learn", help="learn JSON lines one at a time: {\"question\", \"answer\"} or {\"text\"}")
    p.add_argument("model", help="a Hugging Face model name or a local checkpoint")
    p.add_argument("--out", help="where to save (default: the model's own folder)")
    p.add_argument("--file", help="JSON lines to learn (default: standard input)")
    p.add_argument("--every", type=int, default=1000, help="save every N lines (default 1000)")
    p.add_argument("--device")
    p = sub.add_parser("ask", help="answer a question")
    p.add_argument("model")
    p.add_argument("question", nargs="+")
    p.add_argument("--device")
    p = sub.add_parser("facts", help="list what a checkpoint has learned")
    p.add_argument("model")
    p = sub.add_parser("forget", help="remove a subject")
    p.add_argument("model")
    p.add_argument("subject")
    p.add_argument("--out")
    p.add_argument("--device")

    p = sub.add_parser("perplexity", help="compute perplexity on custom texts or WikiText-103")
    p.add_argument("model")
    p.add_argument("--text", action="append", help="text to score (repeatable)")
    p.add_argument("--file", help="text file (one text per line) or JSONL with a 'text' field")
    p.add_argument("--n-docs", type=int, default=50, help="WikiText-103 paragraphs when no text/file is given")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--per-text", action="store_true", help="include per-text perplexity breakdown")
    p.add_argument("--device")

    p = sub.add_parser("eval", help="evaluate learned/custom facts, perplexity, and/or MMLU")
    p.add_argument("model")
    p.add_argument("--file", help="JSONL file of eval items: {\"question\", \"answer\" or \"refs\"}")
    p.add_argument("--perplexity", action="store_true", help="also measure WikiText-103 perplexity")
    p.add_argument("--n-docs", type=int, default=50, help="WikiText-103 paragraphs for --perplexity")
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--mmlu", action="store_true", help="also evaluate on MMLU")
    p.add_argument("--n-mmlu", type=int, default=100)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device")

    p = sub.add_parser("serve", help="serve a model over an OpenAI-compatible streamable HTTP API")
    p.add_argument("model", help="a Hugging Face model name or a local checkpoint")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--save-dir", help="directory for checkpoint saves from API calls")
    p.add_argument("--system", help="default system prompt")
    p.add_argument("--device")
    args = ap.parse_args(argv)

    from . import core

    if args.cmd == "facts":
        from transformers import AutoConfig

        cfg = getattr(AutoConfig.from_pretrained(args.model), core.KEY, None) or {}
        for e in cfg.get("subjects", []):
            for f in e["facts"]:
                print(json.dumps({"subject": e["subject"], "question": f["question"], "answer": f["answer"]}))
        return

    if args.cmd == "learn":
        out = args.out or args.model
        if not os.path.isdir(out) and not args.out:
            sys.exit("give --out for a model that is not a local folder")
        src = out if os.path.isfile(os.path.join(out, "config.json")) else args.model
        model, tok = _load(src, args.device)
        done = (getattr(model.config, core.KEY, None) or {}).get("progress", 0)
        if done:
            print("resuming after %d lines" % done, flush=True)
        n = skipped = 0
        for k, line in enumerate(_lines(args.file)):
            if k < done:
                continue
            try:
                res = core.learn(model, tok, line)
                skipped += sum(not r.written for r in res)
            except (ValueError, KeyError, TypeError) as e:
                skipped += 1
                print("line %d skipped: %s" % (k + 1, e), file=sys.stderr, flush=True)
            model.config.sthiti["progress"] = k + 1
            n += 1
            if (k + 1) % args.every == 0:
                _save(model, tok, out)
                st = core.stats(model)
                print("%d lines | %d facts | %s s per fact | %d not learned" % (
                    k + 1, st["facts"], st.get("seconds_per_fact"), skipped), flush=True)
        if n or not os.path.isdir(out):
            _save(model, tok, out)
        print("done: %d facts in %s" % (core.stats(model)["facts"], out), flush=True)
    elif args.cmd == "ask":
        from . import model as M

        model, tok = _load(args.model, args.device)
        system = (getattr(model.config, core.KEY, None) or {}).get("system")
        print(M.generate(model, tok, [M.chat(tok, " ".join(args.question), system)], 64)[0].strip())
    elif args.cmd == "forget":
        model, tok = _load(args.model, args.device)
        print("forgotten" if core.forget(model, tok, args.subject) else "no such subject")
        _save(model, tok, args.out or args.model)
    elif args.cmd == "perplexity":
        from . import eval as E

        texts = list(args.text or [])
        if args.file:
            for line in _lines(args.file):
                raw = line.strip()
                if raw.startswith("{"):
                    try:
                        obj = json.loads(raw)
                        if isinstance(obj, dict) and "text" in obj:
                            texts.append(str(obj["text"]))
                            continue
                    except json.JSONDecodeError:
                        pass
                texts.append(raw)
        model, tok = _load(args.model, args.device)
        res = E.perplexity(
            model,
            tok,
            texts=texts or None,
            n_docs=args.n_docs,
            max_len=args.max_len,
            batch_size=args.batch_size,
            per_text=args.per_text,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "eval":
        from . import eval as E

        items = [json.loads(line) for line in _lines(args.file)] if args.file else None
        model, tok = _load(args.model, args.device)
        res = E.evaluate(
            model,
            tok,
            items=items,
            run_perplexity=args.perplexity,
            n_wiki=args.n_docs,
            max_len=args.max_len,
            run_mmlu=args.mmlu,
            n_mmlu=args.n_mmlu,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "serve":
        try:
            from . import server as S
        except ImportError as exc:
            sys.exit('serving requires the serve extra: pip install -e ".[serve]" (%s)' % exc)
        S.serve(
            args.model,
            host=args.host,
            port=args.port,
            device=args.device,
            save_dir=args.save_dir,
            system=args.system,
        )


if __name__ == "__main__":
    main()
