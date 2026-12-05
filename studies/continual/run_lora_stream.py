"""LoRA baseline on the exact same WikiBigEdit continual stream as `run_stream.py`.

Reads the exact `rows.jsonl` and `locality.json` from an existing Sthiti run (via `--stream_dir`) so both methods
are scored on the identical 10K -> 20K -> 30K fact stream, or screens WikiBigEdit identically if run standalone.

    python studies/continual/run_lora_stream.py \\
        --model Qwen/Qwen3.5-0.8B \\
        --stream_dir /workspace/runs/stream_q08 \\
        --out /workspace/runs/lora_q08 \\
        --stop_at 10000 --per 50 --epochs 5 --lr 2e-5 --replay 0

Outputs the exact same `results.json` schema as `run_stream.py` (`window_taught`, `window_rephrase`, `window_persona`,
`earlier_taught`, `earlier_rephrase`, `locality_kept`, `locality_unchanged`, `general`, `gpu_max_gb`, timings) and
checkpoints the LoRA adapter + optimizer state every `--checkpoint_every` facts so 10K -> 20K -> 30K resumes cleanly.
"""

from __future__ import annotations

import argparse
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

import common as C  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402
from run_stream import acc, ask, general, load, load_wikibigedit, log, save_json  # noqa: E402

from sthiti.model import chat, matches, turn_end  # noqa: E402


def rows_to_batch(tok, rows, end_ids, device):
    ids_l, lab_l = [], []
    for r in rows:
        p = tok(chat(tok, r["question"], None), add_special_tokens=False)["input_ids"]
        a = tok(r["answer"], add_special_tokens=False)["input_ids"] + list(end_ids)
        ids_l.append(p + a)
        lab_l.append([-100] * len(p) + a)
    T = max(len(x) for x in ids_l)
    ids = torch.full((len(rows), T), tok.pad_token_id)
    lab = torch.full((len(rows), T), -100)
    mask = torch.zeros((len(rows), T), dtype=torch.long)
    for b, (x, y) in enumerate(zip(ids_l, lab_l)):
        ids[b, : len(x)] = torch.tensor(x)
        lab[b, : len(y)] = torch.tensor(y)
        mask[b, : len(x)] = 1
    return ids.to(device), mask.to(device), lab.to(device)


def save_lora_ckpt(pm, opt, progress: int, out_dir: str) -> None:
    tmp, old = out_dir + ".saving", out_dir + ".old"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp, exist_ok=True)
    pm.save_pretrained(tmp)
    torch.save({"optimizer": opt.state_dict(), "progress": progress}, os.path.join(tmp, "trainer_state.pt"))
    if os.path.exists(out_dir):
        shutil.rmtree(old, ignore_errors=True)
        os.replace(out_dir, old)
    os.replace(tmp, out_dir)
    shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "lora_q08"))
    ap.add_argument("--stream_dir", default=None, help="reuse rows.jsonl & locality.json from a Sthiti run for exact parity")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--stop_at", type=int, default=None)
    ap.add_argument("--per", type=int, default=50, help="facts per continual LoRA batch (1 = online SGD, 50 = study setting)")
    ap.add_argument("--epochs", type=int, default=10, help="epochs per batch (matches lora_stream.py)")
    ap.add_argument("--bs", type=int, default=16, help="micro-batch size for LoRA training")
    ap.add_argument("--lr", type=float, default=2e-4, help="AdamW learning rate (2e-4 matches lora_stream.py)")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank")
    ap.add_argument("--alpha", type=int, default=32, help="LoRA alpha")
    ap.add_argument("--replay", type=int, default=0, help="earlier facts mixed into every training step")
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--general_every", type=int, default=5000)
    ap.add_argument("--checkpoint_every", type=int, default=1000)
    ap.add_argument("--eval_batch", type=int, default=64)
    ap.add_argument("--sample", type=int, default=1000)
    ap.add_argument("--max_answer_words", type=int, default=8)
    ap.add_argument("--n_loc", type=int, default=1000)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "adapter")
    rows_path = os.path.join(args.out, "rows.jsonl")
    loc_path = os.path.join(args.out, "locality.json")
    rpath = os.path.join(args.out, "results.json")

    if args.stream_dir and not os.path.exists(rows_path):
        shutil.copyfile(os.path.join(args.stream_dir, "rows.jsonl"), rows_path)
        shutil.copyfile(os.path.join(args.stream_dir, "locality.json"), loc_path)

    base_model, tok = load(args.model)
    end_ids = turn_end(tok)

    if os.path.exists(rows_path) and os.path.exists(rpath):
        with open(rows_path) as f:
            rows = [json.loads(line) for line in f]
        with open(loc_path) as f:
            loc = json.load(f)
        with open(rpath) as f:
            rec = json.load(f)
        pm = PeftModel.from_pretrained(base_model, ckpt, is_trainable=True)
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        state = torch.load(os.path.join(ckpt, "trainer_state.pt"), map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        done = int(state["progress"])
        rec.setdefault("resumed_at", []).append(done)
        log("resuming LoRA after", done, "rows")
    else:
        import peft
        import transformers

        rec = {
            "method": "lora",
            "args": vars(args),
            "env": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
                "gpu": torch.cuda.get_device_name(0),
            },
            "evals": [],
        }
        if os.path.exists(rows_path) and os.path.exists(loc_path):
            with open(rows_path) as f:
                rows = [json.loads(line) for line in f]
            with open(loc_path) as f:
                loc = json.load(f)
            rec["data"] = {"stream": len(rows), "subjects": len({r["subject"].lower() for r in rows}), "locality": len(loc), "source": args.stream_dir}
        else:
            t0 = time.perf_counter()
            pool = load_wikibigedit(args.max_answer_words)
            rows, screened, known = [], 0, 0
            for b in range(0, len(pool), 4096):
                chunk = pool[b : b + 4096]
                for r, a in zip(chunk, ask(base_model, tok, [r["question"] for r in chunk], batch=args.eval_batch)):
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
            out = ask(base_model, tok, [r["loc"] for r in cand], batch=args.eval_batch)
            loc = [{"q": r["loc"], "a": r["loc_ans"], "base": o} for r, o in zip(cand, out) if matches(o, [r["loc_ans"]])]
            loc = loc[: args.n_loc]
            with open(rows_path, "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            save_json(loc, loc_path)
            rec["data"] = {
                "usable": len(pool),
                "screened": screened,
                "already_known": known,
                "stream": len(rows),
                "subjects": len({r["subject"].lower() for r in rows}),
                "locality": len(loc),
                "screen_seconds": round(time.perf_counter() - t0, 1),
            }
        rec["base_general"] = general(base_model, tok)
        torch.cuda.empty_cache()
        log("data", json.dumps(rec["data"]), "base", json.dumps(rec["base_general"]))
        save_json(rec, rpath)

        names = sorted(n for n, m in base_model.named_modules() if isinstance(m, nn.Linear) and ".layers." in n)
        torch.manual_seed(0)
        pm = get_peft_model(
            base_model,
            LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, target_modules=names, bias="none"),
        )
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        done = 0

    rng = random.Random(len(rec.get("resumed_at", [])))
    times = rec.setdefault("seconds", [])[:done]
    rec["seconds"] = times
    target = min(len(rows), args.stop_at) if args.stop_at else len(rows)
    t_last = time.perf_counter()
    step = max(1, int(args.per))
    k = done

    while k < target:
        next_eval = ((k // args.eval_every) + 1) * args.eval_every
        next_ckpt = ((k // args.checkpoint_every) + 1) * args.checkpoint_every
        end = min(target, k + step, next_eval, next_ckpt)
        chunk = rows[k:end]
        earlier = rows[:k]

        t0 = time.perf_counter()
        pm.train()
        for _ in range(args.epochs):
            order = list(range(len(chunk)))
            rng.shuffle(order)
            for s in range(0, len(order), args.bs):
                batch_rows = [chunk[i] for i in order[s : s + args.bs]]
                if args.replay and earlier:
                    batch_rows = batch_rows + rng.sample(earlier, min(args.replay, len(earlier)))
                ids, mask, lab = rows_to_batch(tok, batch_rows, end_ids, pm.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = pm(input_ids=ids, attention_mask=mask, labels=lab).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        per_fact = (time.perf_counter() - t0) / max(1, len(chunk))
        times.extend([round(per_fact, 4)] * len(chunk))

        n = end
        k = end
        if n % 250 == 0 or (step >= 250 and n % step == 0):
            w = [t for t in times[-250:] if t]
            log(
                "LoRA %d facts | %.3f s per fact (last 250) | GPU %.1f GB"
                % (n, sum(w) / max(1, len(w)), torch.cuda.max_memory_allocated() / 1e9)
            )
        if n % args.checkpoint_every == 0:
            save_lora_ckpt(pm, opt, n, ckpt)
        if n % args.eval_every and n != target:
            continue

        t0 = time.perf_counter()
        pm.eval()
        w0 = max(0, n - args.eval_every)
        win, early = rows[w0:n], rows[:w0]
        sample = rng.sample(early, min(args.sample, len(early))) if early else []
        eb = args.eval_batch
        loc_now = ask(pm, tok, [x["q"] for x in loc], batch=eb)
        ev = {
            "facts": n,
            "window_taught": acc(pm, tok, [x["question"] for x in win], [x["answer"] for x in win], batch=eb),
            "window_rephrase": acc(pm, tok, [x["rephrase"] for x in win], [x["answer"] for x in win], batch=eb),
            "window_persona": acc(pm, tok, [x["persona"] for x in win], [x["answer"] for x in win], batch=eb),
            "earlier_taught": acc(pm, tok, [x["question"] for x in sample], [x["answer"] for x in sample], batch=eb)
            if sample else None,
            "earlier_rephrase": acc(pm, tok, [x["rephrase"] for x in sample], [x["answer"] for x in sample], batch=eb)
            if sample else None,
            "locality_kept": round(sum(matches(a, [x["a"]]) for a, x in zip(loc_now, loc)) / max(1, len(loc)), 4),
            "locality_unchanged": round(sum(a == x["base"] for a, x in zip(loc_now, loc)) / max(1, len(loc)), 4),
            "gpu_max_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "seconds_per_fact_window": round(sum(t for t in times[w0:n] if t) / max(1, n - w0), 4),
            "wall_seconds_window": round(time.perf_counter() - t_last, 1),
        }
        if n % args.general_every == 0 or n == target:
            ev["general"] = general(pm, tok)
        ev["eval_seconds"] = round(time.perf_counter() - t0, 1)
        torch.cuda.empty_cache()
        rec["evals"].append(ev)
        save_json(rec, rpath)
        log("eval", json.dumps(ev))
        t_last = time.perf_counter()

    save_lora_ckpt(pm, opt, target, ckpt)
    if target < len(rows):
        log("LORA_MILESTONE_DONE", json.dumps({"progress": target, "stream_total": len(rows)}))
        return
    pm.eval()
    probe = random.Random(2).sample(rows, min(1000, len(rows)))
    final = {"questions": [r["question"] for r in probe], "answers": ask(pm, tok, [r["question"] for r in probe], batch=args.eval_batch)}
    save_json(final, os.path.join(args.out, "final_answers.json"))
    rec["final"] = {
        "facts": len(rows),
        "all_taught_sample": acc(pm, tok, final["questions"], [r["answer"] for r in probe], batch=args.eval_batch),
    }
    save_json(rec, rpath)
    log("LORA_STREAM_DONE", json.dumps(rec["final"]))


if __name__ == "__main__":
    main()
