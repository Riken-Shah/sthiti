"""Perplexity and accuracy evaluation for Sthiti models (CUDA, MPS, and CPU)."""

from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from . import core
from . import model as M

_WIKI_PARAS: List[str] = []
_MMLU_CACHE: Dict[tuple, List[Dict]] = {}


def _wikitext_paragraphs(n_docs: int) -> List[str]:
    """Fixed WikiText-103 test paragraphs (>400 chars, skipping headings), streamed and cached in memory."""
    if len(_WIKI_PARAS) < n_docs:
        from datasets import load_dataset

        paras: List[str] = []
        for row in load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test", streaming=True):
            text = row["text"].strip()
            if len(text) > 400 and not text.startswith("="):
                paras.append(text)
                if len(paras) >= n_docs:
                    break
        _WIKI_PARAS[:] = paras
    return _WIKI_PARAS[:n_docs]


def _mmlu_items(n: int, seed: int = 0) -> List[Dict]:
    key = (n, seed)
    if key not in _MMLU_CACHE:
        from datasets import load_dataset

        ds = load_dataset("cais/mmlu", "all", split="test")
        k = min(n, len(ds))
        idx = random.Random(seed).sample(range(len(ds)), k)
        items = []
        for i in idx:
            r = ds[i]
            q = r["question"] + "\n" + "\n".join("%s. %s" % (L, c) for L, c in zip("ABCD", r["choices"]))
            items.append({"question": q + "\nAnswer with the letter only.", "answer_idx": int(r["answer"])})
        _MMLU_CACHE[key] = items
    return _MMLU_CACHE[key]


def _safe_exp(x: float) -> float:
    return math.exp(min(x, 700.0))


@torch.no_grad()
def perplexity(
    model,
    tokenizer,
    texts: Optional[Union[str, Sequence[str]]] = None,
    *,
    n_docs: int = 50,
    max_len: int = 256,
    batch_size: int = 8,
    per_text: bool = False,
) -> Dict:
    """Compute token-level perplexity on custom texts or fixed WikiText-103 test paragraphs."""
    t0 = time.perf_counter()
    if texts is None:
        source = "wikitext-103-test"
        docs = _wikitext_paragraphs(n_docs)
    elif isinstance(texts, str):
        source = "custom"
        docs = [texts]
    else:
        source = "custom"
        docs = [str(t) for t in texts if str(t).strip()]

    if not docs:
        raise ValueError("at least one non-empty text is required to compute perplexity")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    total_nll = 0.0
    total_tokens = 0
    breakdown: List[Dict] = []

    try:
        for s in range(0, len(docs), batch_size):
            chunk = docs[s : s + batch_size]
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_len,
            )
            ids = enc["input_ids"].to(model.device)
            mask = enc["attention_mask"].to(model.device)
            if ids.shape[1] < 2:
                continue

            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
            targets = ids[:, 1:]
            valid = mask[:, 1:].bool()
            n_valid = int(valid.sum().item())
            if n_valid == 0:
                continue

            nll_flat = F.cross_entropy(logits[valid], targets[valid], reduction="none")
            total_nll += float(nll_flat.sum().item())
            total_tokens += n_valid

            if per_text:
                counts = valid.sum(dim=1).tolist()
                offset = 0
                for text, cnt in zip(chunk, counts):
                    if cnt > 0:
                        t_nll = float(nll_flat[offset : offset + cnt].sum().item())
                        mean_t = t_nll / cnt
                        breakdown.append({
                            "text": text[:160],
                            "tokens": cnt,
                            "mean_nll": round(mean_t, 4),
                            "perplexity": round(_safe_exp(mean_t), 4),
                        })
                        offset += cnt
    finally:
        tokenizer.padding_side = side

    if total_tokens == 0:
        raise ValueError("texts must tokenize to at least 2 tokens to compute perplexity")

    mean_nll = total_nll / total_tokens
    out = {
        "source": source,
        "perplexity": round(_safe_exp(mean_nll), 4),
        "mean_nll": round(mean_nll, 4),
        "tokens": total_tokens,
        "texts": len(docs),
        "seconds": round(time.perf_counter() - t0, 3),
    }
    if per_text:
        out["per_text"] = breakdown
    return out


@torch.no_grad()
def evaluate_facts(
    model,
    tokenizer,
    items: Optional[Sequence[Dict]] = None,
    *,
    system: Optional[str] = None,
    max_new_tokens: int = 32,
    batch_size: int = 16,
) -> Dict:
    """Evaluate exact whole-word recall on learned facts (default) or a custom list of QA items."""
    t0 = time.perf_counter()
    if items is None:
        eval_items = core.facts(model)
    else:
        eval_items = list(items)

    if system is None:
        system = (getattr(model.config, core.KEY, None) or {}).get("system")

    if not eval_items:
        return {"accuracy": None, "correct": 0, "total": 0, "seconds": 0.0, "results": []}

    prompts = [M.chat(tokenizer, str(it["question"]), system) for it in eval_items]
    preds = M.generate(model, tokenizer, prompts, max_new=max_new_tokens, batch=batch_size)

    rows = []
    correct = 0
    for it, pred in zip(eval_items, preds):
        pred_clean = pred.strip()
        refs = list(it["refs"]) if it.get("refs") else ([str(it["answer"])] if it.get("answer") is not None else [])
        ok = M.matches(pred_clean, refs) if refs else False
        correct += int(ok)
        rows.append({
            "subject": it.get("subject"),
            "question": it["question"],
            "expected": refs[0] if len(refs) == 1 else refs,
            "prediction": pred_clean,
            "match": ok,
        })

    return {
        "accuracy": round(correct / len(eval_items), 4),
        "correct": correct,
        "total": len(eval_items),
        "seconds": round(time.perf_counter() - t0, 3),
        "results": rows,
    }


@torch.no_grad()
def evaluate_mmlu(
    model,
    tokenizer,
    *,
    n: int = 100,
    batch_size: int = 16,
    seed: int = 0,
) -> Dict:
    """Evaluate multiple-choice accuracy on a deterministic subset of MMLU test."""
    t0 = time.perf_counter()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    items = _mmlu_items(n, seed=seed)
    letters = [tokenizer.encode(L, add_special_tokens=False)[0] for L in "ABCD"]
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    right = 0
    try:
        for s in range(0, len(items), batch_size):
            chunk = items[s : s + batch_size]
            prompts = [M.chat(tokenizer, c["question"], system=None) for c in chunk]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            logits = model(**enc, use_cache=False).logits[:, -1, letters].float()
            preds = logits.argmax(dim=-1).tolist()
            right += sum(int(p == c["answer_idx"]) for p, c in zip(preds, chunk))
    finally:
        tokenizer.padding_side = side

    return {
        "accuracy": round(right / max(1, len(items)), 4),
        "correct": right,
        "total": len(items),
        "seed": seed,
        "seconds": round(time.perf_counter() - t0, 3),
    }


def evaluate(
    model,
    tokenizer,
    *,
    items: Optional[Sequence[Dict]] = None,
    run_perplexity: bool = False,
    perplexity_texts: Optional[Union[str, Sequence[str]]] = None,
    n_wiki: int = 50,
    max_len: int = 256,
    run_mmlu: bool = False,
    n_mmlu: int = 100,
    system: Optional[str] = None,
    max_new_tokens: int = 32,
    batch_size: int = 16,
) -> Dict:
    """Unified evaluation report: QA accuracy, optional perplexity, optional MMLU, and Sthiti stats."""
    t0 = time.perf_counter()
    report: Dict = {"stats": core.stats(model)}

    if items is not None or core.facts(model):
        report["facts"] = evaluate_facts(
            model,
            tokenizer,
            items=items,
            system=system,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )

    if run_perplexity or perplexity_texts is not None:
        report["perplexity"] = perplexity(
            model,
            tokenizer,
            texts=perplexity_texts,
            n_docs=n_wiki,
            max_len=max_len,
            batch_size=min(batch_size, 8),
        )

    if run_mmlu:
        report["mmlu"] = evaluate_mmlu(model, tokenizer, n=n_mmlu, batch_size=batch_size)

    report["total_seconds"] = round(time.perf_counter() - t0, 3)
    return report
