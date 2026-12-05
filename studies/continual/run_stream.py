"""A long stream of new facts, one `sthiti.learn` per question and answer, from WikiBigEdit (real Wikidata changes
of 2024 in time order; Hugging Face `lukasthede/WikiBigEdit`, Apache 2.0).

    python run_stream.py --out runs/stream_q08 --n 10000           # one GPU; rerun the same command to resume

The model is loaded and saved with plain transformers. Only rows the model as released answers wrongly are kept (new
knowledge). Each row is learned before the next is read. Every --eval_every rows the script measures: the last
window in its taught wording, its rephrasing and its persona wording; a sample of all earlier rows (what is
retained); unrelated facts the model knew (WikiBigEdit's locality questions); and the time per fact and the width
the feed-forward layers have grown to. WikiText perplexity and MMLU are measured every --general_every rows. The
model is checkpointed with save_pretrained, so killing the run and starting it again continues where it stopped.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "studies", "fact-neurons"))

import common as C  # noqa: E402  (the study's WikiText and MMLU scorers)
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import sthiti  # noqa: E402
from sthiti.model import chat, generate, matches  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save_json(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def text(x):
    """A field as clean text: the first item of a list, numbers as written, missing values (None, NaN) as ""."""
    if isinstance(x, list):
        x = x[0] if x else ""
    if isinstance(x, str):
        return x.strip()
    if isinstance(x, bool) or x is None:
        return ""
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        return "" if x != x else (str(int(x)) if x.is_integer() else str(x))
    return ""


def load_wikibigedit(max_words):
    from huggingface_hub import snapshot_download

    root = snapshot_download("lukasthede/WikiBigEdit", repo_type="dataset")
    rows, seen = [], set()
    for path in sorted(glob.glob(os.path.join(root, "wiki_big_edit_*.json"))):
        stamp = os.path.basename(path)[len("wiki_big_edit_") : -len(".json")]
        with open(path) as f:
            data = json.load(f)
        for k, r in enumerate(data):
            q, a, s = text(r.get("update")), text(r.get("ans")), text(r.get("subject"))
            if not q or not a or not s or s.lower() not in q.lower() or len(a.split()) > max_words or (q, a) in seen:
                continue
            seen.add((q, a))
            rows.append(
                {
                    "id": "%s/%d" % (stamp, k),
                    "question": q,
                    "answer": a,
                    "subject": s,
                    "rephrase": text(r.get("rephrase")),
                    "persona": text(r.get("personas")),
                    "loc": text(r.get("loc")),
                    "loc_ans": text(r.get("loc_ans")),
                    "tag": r.get("tag"),
                }
            )
    return rows


def ask(model, tok, questions, batch=128):
    if not questions:
        return []
    out = generate(model, tok, [chat(tok, q, None) for q in questions], 16, batch)
    return [o.strip().split("\n")[0].strip() for o in out]


def acc(model, tok, questions, refs, batch=128):
    pairs = [(q, r) for q, r in zip(questions, refs) if q]
    out = ask(model, tok, [q for q, _ in pairs], batch=batch)
    return round(sum(matches(a, [r]) for a, (_, r) in zip(out, pairs)) / max(1, len(pairs)), 4)


def general(model, tok):
    tok.padding_side = "left"
    g = C.general(model, tok)
    torch.cuda.empty_cache()
    return g


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    return model, tok


def checkpoint(model, tok, out):
    tmp, old = out + ".saving", out + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tok.save_pretrained(tmp)
    if os.path.exists(out):
        shutil.rmtree(old, ignore_errors=True)
        os.replace(out, old)
    os.replace(tmp, out)
    shutil.rmtree(old, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "stream_q08"))
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--stop_at", type=int, default=None, help="pause after this many rows (allows 10K -> 20K -> 30K milestones from one pre-screened stream)")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--general_every", type=int, default=5000)
    ap.add_argument("--checkpoint_every", type=int, default=1000)
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--max_answer_words", type=int, default=8)
    ap.add_argument("--n_loc", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=1, help="facts learned per batch (1 = exact 1-by-1; 50 = ~5-8x faster)")
    ap.add_argument("--fit_batch", type=int, default=16, help="value-fitting micro-batch size")
    ap.add_argument("--eval_batch", type=int, default=128, help="eval generation batch size (use 64 on 24 GB GPUs)")
    ap.add_argument("--steps", type=int, default=20, help="Adam steps per value fit (20 = default, 10 = ~1.8x faster)")
    ap.add_argument("--lr_rel", type=float, default=0.1, help="relative step size for value fit (0.15 with steps=10)")
    ap.add_argument("--single_layer", action="store_true", help="only widen learning layer in VRAM + save compact delta (fits 24 GB GPUs up to 30K+)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "model")
    delta_path = os.path.join(args.out, "sthiti_delta.safetensors")
    rows_path, loc_path = os.path.join(args.out, "rows.jsonl"), os.path.join(args.out, "locality.json")
    rpath = os.path.join(args.out, "results.json")
    learn_opts = {"steps": args.steps, "lr_rel": args.lr_rel, "pad_all_layers": not args.single_layer}

    def save_ckpt(model, tok):
        if args.single_layer:
            sthiti.save_delta(model, delta_path)
        else:
            checkpoint(model, tok, ckpt)

    if os.path.exists(rows_path) and os.path.exists(rpath):
        with open(rows_path) as f:
            rows = [json.loads(line) for line in f]
        with open(loc_path) as f:
            loc = json.load(f)
        with open(rpath) as f:
            rec = json.load(f)
        if args.single_layer and os.path.exists(delta_path):
            model, tok = load(args.model)
            sthiti.load_delta(model, tok, delta_path, **learn_opts)
        else:
            model, tok = load(ckpt if os.path.exists(ckpt) else args.model)
        done = (getattr(model.config, "sthiti", None) or {}).get("progress", 0)
        rec.setdefault("resumed_at", []).append(done)
        log("resuming after", done, "rows")
    else:
        model, tok = load(args.model)
        import transformers

        rec = {
            "args": vars(args),
            "env": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "sthiti": sthiti.__version__,
                "gpu": torch.cuda.get_device_name(0),
            },
            "evals": [],
        }
        t0 = time.perf_counter()
        pool = load_wikibigedit(args.max_answer_words)
        rows, screened, known = [], 0, 0
        for b in range(0, len(pool), 4096):  # keep, in time order, the rows the model as released answers wrongly
            chunk = pool[b : b + 4096]
            for r, a in zip(chunk, ask(model, tok, [r["question"] for r in chunk])):
                screened += 1
                if matches(a, [r["answer"]]):
                    known += 1
                else:
                    rows.append(r)
            if len(rows) >= args.n:
                break
        rows = rows[: args.n]
        used = {r["id"] for r in rows}
        cand = [r for r in pool[-30000:] if r["id"] not in used and r["loc"] and r["loc_ans"]]
        random.Random(0).shuffle(cand)
        cand = cand[: 6 * args.n_loc]
        out = ask(model, tok, [r["loc"] for r in cand])
        loc = [{"q": r["loc"], "a": r["loc_ans"], "base": o} for r, o in zip(cand, out) if matches(o, [r["loc_ans"]])]
        loc = loc[: args.n_loc]
        with open(rows_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        save_json(loc, loc_path)
        rec["data"] = {"usable": len(pool), "screened": screened, "already_known": known, "stream": len(rows),
                       "subjects": len({r["subject"].lower() for r in rows}), "locality": len(loc),
                       "screen_seconds": round(time.perf_counter() - t0, 1)}  # fmt: skip
        rec["base_general"] = general(model, tok)
        torch.cuda.empty_cache()
        log("data", json.dumps(rec["data"]), "base", json.dumps(rec["base_general"]))
        save_json(rec, rpath)
        done = 0

    rng = random.Random(len(rec.get("resumed_at", [])))
    times = rec.setdefault("seconds", [])[:done]
    rec["seconds"] = times
    target = min(len(rows), args.stop_at) if args.stop_at else len(rows)
    t_last = time.perf_counter()
    step = max(1, int(args.batch))
    k = done
    while k < target:
        next_eval = ((k // args.eval_every) + 1) * args.eval_every
        next_ckpt = ((k // args.checkpoint_every) + 1) * args.checkpoint_every
        end = min(target, k + step, next_eval, next_ckpt)
        chunk = rows[k:end]
        if len(chunk) == 1:
            r = chunk[0]
            try:
                res = sthiti.learn(
                    model, tok, {"question": r["question"], "answer": r["answer"], "subject": r["subject"]}, **learn_opts
                )
                times.append(round(res[0].seconds, 4))
            except (ValueError, KeyError) as e:
                times.append(None)
                log("row %d skipped: %s" % (k, e))
        else:
            batch_items = [{"question": r["question"], "answer": r["answer"], "subject": r["subject"]} for r in chunk]
            try:
                res = sthiti.learn_batch(model, tok, batch_items, fit_batch=args.fit_batch, **learn_opts)
                times.extend(round(r.seconds, 4) for r in res)
            except (ValueError, KeyError):
                for idx_c, it in enumerate(batch_items):
                    try:
                        res = sthiti.learn(model, tok, it, **learn_opts)
                        times.append(round(res[0].seconds, 4))
                    except (ValueError, KeyError) as e:
                        times.append(None)
                        log("row %d skipped: %s" % (k + idx_c, e))
        n = end
        k = end
        model.config.sthiti["progress"] = n
        if n % 250 == 0 or (step >= 250 and n % step == 0):
            st = sthiti.stats(model)
            w = [t for t in times[-250:] if t]
            log(
                "%d facts | %.3f s per fact (last 250) | on %s, off %s | +%d neurons per layer | GPU %.1f GB"
                % (
                    n,
                    sum(w) / max(1, len(w)),
                    st.get("on"),
                    st.get("switched_off"),
                    st["added_neurons_per_layer"],
                    torch.cuda.max_memory_allocated() / 1e9,
                )
            )
        if n % args.checkpoint_every == 0:
            save_ckpt(model, tok)
        if n % args.eval_every and n != target:
            continue
        t0 = time.perf_counter()
        w0 = max(0, n - args.eval_every)
        win, early = rows[w0:n], rows[:w0]
        sample = rng.sample(early, min(args.sample, len(early))) if early else []
        eb = args.eval_batch
        loc_now = ask(model, tok, [x["q"] for x in loc], batch=eb)
        ev = {
            "facts": n,
            "window_taught": acc(model, tok, [x["question"] for x in win], [x["answer"] for x in win], batch=eb),
            "window_rephrase": acc(model, tok, [x["rephrase"] for x in win], [x["answer"] for x in win], batch=eb),
            "window_persona": acc(model, tok, [x["persona"] for x in win], [x["answer"] for x in win], batch=eb),
            "earlier_taught": acc(model, tok, [x["question"] for x in sample], [x["answer"] for x in sample], batch=eb)
            if sample else None,
            "earlier_rephrase": acc(model, tok, [x["rephrase"] for x in sample], [x["answer"] for x in sample], batch=eb)
            if sample else None,
            "locality_kept": round(sum(matches(a, [x["a"]]) for a, x in zip(loc_now, loc)) / max(1, len(loc)), 4),
            "locality_unchanged": round(sum(a == x["base"] for a, x in zip(loc_now, loc)) / max(1, len(loc)), 4),
            "stats": sthiti.stats(model),
            "gpu_max_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "seconds_per_fact_window": round(sum(t for t in times[w0:n] if t) / max(1, n - w0), 4),
            "wall_seconds_window": round(time.perf_counter() - t_last, 1),
        }  # fmt: skip
        if n % args.general_every == 0 or n == target:
            ev["general"] = general(model, tok)
        ev["eval_seconds"] = round(time.perf_counter() - t0, 1)
        torch.cuda.empty_cache()
        rec["evals"].append(ev)
        save_json(rec, rpath)
        log("eval", json.dumps({x: y for x, y in ev.items() if x != "stats"}))
        t_last = time.perf_counter()

    save_ckpt(model, tok)
    if target < len(rows):
        log("MILESTONE_DONE", json.dumps({"progress": target, "stream_total": len(rows), "stats": sthiti.stats(model)}))
        return
    probe = random.Random(2).sample(rows, min(1000, len(rows)))
    final = {"questions": [r["question"] for r in probe], "answers": ask(model, tok, [r["question"] for r in probe], batch=args.eval_batch)}
    save_json(final, os.path.join(args.out, "final_answers.json"))
    if args.single_layer:
        size = os.path.getsize(delta_path)
    else:
        size = sum(os.path.getsize(os.path.join(ckpt, x)) for x in os.listdir(ckpt))
    rec["final"] = {"facts": len(rows), "stats": sthiti.stats(model), "checkpoint_gb": round(size / 1e9, 2),
                    "all_taught_sample": acc(model, tok, final["questions"], [r["answer"] for r in probe], batch=args.eval_batch)}  # fmt: skip
    save_json(rec, rpath)
    log("STREAM_DONE", json.dumps(rec["final"]))


if __name__ == "__main__":
    main()
