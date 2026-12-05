"""Teach a Hugging Face model new facts, one question and answer at a time, by editing its own weights.

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import sthiti

    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")

    for item in stream:                                    # {"question": "...", "answer": "..."}
        sthiti.learn(model, tokenizer, item)

    model.save_pretrained("qwen-with-facts")                # a plain checkpoint: AutoModelForCausalLM loads it

Each subject gets two new neurons in one early feed-forward layer: they recognise the subject's name, stay silent on
everything else, and add the answer when the name appears. The model's existing weights are never changed. Every
layer is widened by the same amount (zeros except in the learning layer) so the checkpoint keeps one feed-forward
width, and what learning needs next is kept in `config.sthiti`, so a saved model can keep learning after it is loaded
again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

import torch

from . import model as M
from .fit import default_texts, fit_values
from .memory import Calibration, D, Memory, dense_triple, grow
from .selflearn import quiz, sentences, to_facts

KEY = "sthiti"
FORMAT = 3
CALIBRATION_FORMAT = "sthiti.calibration/1"
log = logging.getLogger("sthiti")
_OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
_STATES: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()
_CREATE = threading.Lock()


@dataclass
class Learned:
    """What happened to one fact."""

    subject: str
    question: str
    answer: str
    written: bool                   # the subject's neurons are on
    note: str = ""                  # why not, or what else changed
    loss_before: float = float("nan")
    loss_after: float = float("nan")
    switched_off: List[str] = field(default_factory=list)   # other subjects this one switched off
    seconds: float = float("nan")
    source: Optional[str] = None


def learn(model, tokenizer, item: Union[Dict, str], **options) -> List[Learned]:
    """Learn one item into the model's weights and return what happened.

    `item` is a dict or a JSON string: {"question": ..., "answer": ...}, optionally with "subject" (the name the
    question is about; asked of the model when missing). An item with only {"text": ...} is learned without an answer
    key: the model writes its own study questions about each sentence, keeps the ones it answers the same way with the
    sentence in front of it, and learns those.

    Options, used on the first item and kept in `config.sthiti`: layer (default a fifth of the way up), system (the
    system prompt facts are learned and asked under; default none), steps (20), negatives (texts the neurons must
    stay silent on; default WikiText-103 and PopQA), cache_dir, pad_all_layers (default True; False keeps only the
    learning layer widened in VRAM until `sync_layers(model)` is called).
    """
    if isinstance(item, str):
        item = json.loads(item)
    st = _state(model, tokenizer, options)
    with st.lock:
        if not item.get("question") and item.get("text"):
            return st.read(model, tokenizer, str(item["text"]))
        return [st.learn(model, tokenizer, item)]


def learn_batch(
    model,
    tokenizer,
    items: List[Union[Dict, str]],
    *,
    fit_batch: int = 16,
    **options,
) -> List[Learned]:
    """Learn a batch of items together (batched key extraction, ceiling check, and value fitting; no replay)."""
    parsed = [json.loads(it) if isinstance(it, str) else dict(it) for it in items]
    if not parsed:
        return []
    st = _state(model, tokenizer, options)
    with st.lock:
        return st.learn_batch(model, tokenizer, parsed, fit_batch=fit_batch)


def sync_layers(model) -> int:
    """Pad all non-learning feed-forward layers with zeros to match the learning layer before `save_pretrained`."""
    cfg = getattr(model.config, KEY, None)
    if not cfg:
        return 0
    layers = M.decoder_layers(model)
    ffns = [M.find_ffn(b) for b in layers]
    _, (g_learn, _, _) = dense_triple(ffns[int(cfg["layer"])])
    target = g_learn.out_features
    padded = 0
    for f in ffns:
        _, (g, _, _) = dense_triple(f)
        diff = target - g.out_features
        if diff > 0:
            grow(f, diff)
            padded += 1
    M.text_config(model).intermediate_size = target
    return padded


def save_delta(model, path: str) -> str:
    """Save only `config.sthiti` and the single learning layer's added neuron slice (compact & fast on 24 GB GPUs)."""
    from safetensors.torch import save_file

    cfg = getattr(model.config, KEY, None)
    if not cfg:
        raise ValueError("model has no sthiti state to save")
    layers = M.decoder_layers(model)
    ffn = M.find_ffn(layers[int(cfg["layer"])])
    _, (g, u, d) = dense_triple(ffn)
    w0 = int(cfg["base_width"])
    tensors = {
        "gate_extra": g.weight[w0:].detach().cpu().contiguous(),
        "up_extra": u.weight[w0:].detach().cpu().contiguous(),
        "down_extra": d.weight[:, w0:].detach().cpu().contiguous(),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata={"sthiti": json.dumps(cfg)})
    os.replace(tmp, path)
    return path


def load_delta(model, tokenizer, path: str, **options):
    """Restore a compact delta saved by `save_delta` onto a fresh base model without padding other layers."""
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        meta = f.metadata()
        cfg = json.loads(meta["sthiti"])
        ge = f.get_tensor("gate_extra")
        ue = f.get_tensor("up_extra")
        de = f.get_tensor("down_extra")

    layers = M.decoder_layers(model)
    ffn = M.find_ffn(layers[int(cfg["layer"])])
    _, (g, u, d) = dense_triple(ffn)
    w0 = int(cfg["base_width"])
    extra = ge.shape[0]
    if g.out_features < w0 + extra:
        grow(ffn, w0 + extra - g.out_features)
        _, (g, u, d) = dense_triple(ffn)
    with torch.no_grad():
        g.weight[w0 : w0 + extra].copy_(ge.to(g.weight.device, g.weight.dtype))
        u.weight[w0 : w0 + extra].copy_(ue.to(u.weight.device, u.weight.dtype))
        d.weight[:, w0 : w0 + extra].copy_(de.to(d.weight.device, d.weight.dtype))
    model.config.sthiti = cfg
    opts = dict(options)
    opts.setdefault("pad_all_layers", False)
    _state(model, tokenizer, opts)
    return model


def facts(model) -> List[Dict]:
    """Every fact the model has learned, with its subject."""
    cfg = getattr(model.config, KEY, None) or {}
    return [{"subject": e["subject"], **f} for e in cfg.get("subjects", []) for f in e["facts"]]


def forget(model, tokenizer, subject: str) -> bool:
    """Remove everything learned about a subject; its neurons are zeroed. Subjects it had switched off come back."""
    st = _state(model, tokenizer, {})
    with st.lock:
        return st.forget(model, tokenizer, subject)


def stats(model) -> Dict:
    """Counts and sizes: subjects, facts, how many are on, the extra neurons per layer, and seconds per fact."""
    cfg = getattr(model.config, KEY, None) or {}
    width = M.text_config(model).intermediate_size
    st = _STATES.get(model)
    if st is not None:
        _, (g, _, _) = dense_triple(st.ffn)
        width = max(width, g.out_features)
    out = {"subjects": len(cfg.get("subjects", [])), "facts": len(facts(model)), "layer": cfg.get("layer"),
           "added_neurons_per_layer": width - cfg.get("base_width", width), "progress": cfg.get("progress", 0)}
    if st is not None and st.memory.n:
        on = int(st.memory.active().sum())
        out.update({"on": on, "switched_off": st.memory.n - on,
                    "seconds_per_fact": round(st.seconds / max(1, st.learned), 4)})
    return out


def _state(model, tokenizer, options: Dict) -> "_State":
    with _CREATE:
        st = _STATES.get(model)
        if st is None:
            st = _State(model, tokenizer, options)
            _STATES[model] = st
        return st


class _State:
    """What learning needs besides the weights; rebuilt from them and `config.sthiti` after the model is reloaded."""

    def __init__(self, model, tok, options: Dict):
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if not getattr(tok, "is_fast", False):
            raise ValueError("a fast tokenizer is needed (it reports where each token sits in the text)")
        layers = M.decoder_layers(model)
        tc = M.text_config(model)
        cfg = getattr(model.config, KEY, None)
        if cfg is None:
            layer = options.get("layer")
            cfg = {"format": FORMAT, "layer": M.default_layer(len(layers)) if layer is None else int(layer),
                   "system": options.get("system"), "steps": int(options.get("steps", 20)),
                   "lr_rel": float(options.get("lr_rel", 0.1)), "cap_rel": float(options.get("cap_rel", 2.5)),
                   "base_model": M.name_of(model), "base_width": int(tc.intermediate_size), "slots": 0,
                   "free": [], "subjects": [], "progress": 0,
                   "negatives": "default" if options.get("negatives") is None else _digest(options["negatives"])}
        self.cfg = cfg
        self.layer = int(cfg["layer"])
        self.ffns = [M.find_ffn(b) for b in layers]
        self.ffn, self.block = self.ffns[self.layer], layers[self.layer]
        self.pad_all_layers = bool(options.get("pad_all_layers", True))
        _check(self.ffns, tc, learn_layer=self.layer if not self.pad_all_layers else None)
        self.d = M.hidden_size(model)
        self.system = cfg.get("system")
        self.negatives = options.get("negatives")
        self.cache_dir = options.get("cache_dir") or os.environ.get("STHITI_CACHE") or os.path.join(
            os.path.expanduser("~"), ".cache", "sthiti")
        dev = next(model.parameters()).device
        self.memory = Memory(self.d, dev if dev.type == "cuda" else "cpu")
        self.memory.entries = cfg["subjects"]                 # one list: the config's journal is the memory's
        self.end_ids = M.turn_end(tok)
        self.lock = threading.RLock()
        self.calib: Optional[Calibration] = None
        self.mu = self.cdir = None
        self.seconds, self.learned = 0.0, 0
        model.config.sthiti = cfg
        if cfg["subjects"]:
            self.rebuild(model, tok)

    # ------------------------------------------------------------------------------------------------ calibration
    def calibration(self, model, tok) -> Calibration:
        if self.calib is not None:
            return self.calib
        ident = {"format": CALIBRATION_FORMAT, "model": self.cfg["base_model"], "layer": self.layer,
                 "system": self.system, "negatives": self.cfg["negatives"], "hidden": self.d,
                 "weights": _fingerprint(model, self.layer)}
        path = os.path.join(self.cache_dir, "calibration",
                            hashlib.sha1(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:20] + ".safetensors")
        dev = self.memory.device
        if os.path.exists(path):
            from safetensors import safe_open

            with safe_open(path, "pt") as f:
                meta = f.metadata()
                t = {k: f.get_tensor(k) for k in f.keys()}
            self.calib = Calibration(t["neg"], t["neg_text"], json.loads(meta["texts"]), mu=t["mu"], cdir=t["cdir"],
                                     snr=float(meta["snr"]), S_chol=t["S_chol"], device=dev)
        else:
            t0 = time.perf_counter()
            texts = self.negatives if self.negatives is not None else default_texts(tok, self.system)
            log.info("reading %d texts at layer %d to learn what to stay silent on (once per model)",
                     len(texts), self.layer)
            neg, tid = M.ffn_inputs_all(model, tok, self.ffn, texts)
            self.calib = Calibration(neg, tid, texts, device=dev)
            log.info("%d tokens in %.0f s", len(neg), time.perf_counter() - t0)
            from safetensors.torch import save_file

            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            save_file(self.calib.tensors(), tmp, metadata={"format": CALIBRATION_FORMAT, "snr": str(self.calib.snr),
                                                           "texts": json.dumps(self.calib.texts)})
            os.replace(tmp, path)
        self.mu, self.cdir = self.calib.mu.to(dev), self.calib.cdir.to(dev)
        return self.calib

    # ------------------------------------------------------------------------------------------------ weights
    def _cols(self, slots) -> torch.Tensor:
        return torch.tensor([self.cfg["base_width"] + 2 * s for s in slots], dtype=torch.long)

    def _slot(self, model) -> int:
        cfg = self.cfg
        if cfg["free"]:
            return cfg["free"].pop(0)
        slot = cfg["slots"]
        tc = M.text_config(model)
        _, (g, _, _) = dense_triple(self.ffn)
        cur_width = g.out_features
        capacity = (cur_width - cfg["base_width"]) // 2
        if slot >= capacity:                                   # widen in steps of a quarter or 64 slots
            extra = 2 * max(64, capacity // 4)
            if self.pad_all_layers:
                for f in self.ffns:
                    grow(f, extra)
                tc.intermediate_size = cur_width + extra
            else:
                grow(self.ffn, extra)
        cfg["slots"] = slot + 1
        return slot

    @torch.no_grad()
    def write(self, rows) -> None:
        """Write the neuron pairs of these subjects (memory rows) into the learning layer: zeros when switched off."""
        rows = list(rows)
        if not rows:
            return
        mem = self.memory
        idx = torch.tensor(rows, dtype=torch.long, device=mem.device)
        on = mem.active()[idx]
        G = mem.gate_rows(rows, self.mu, self.cdir)
        V = mem.V[idx] * on[:, None]
        cd = self.cdir[None, :].expand(len(rows), -1) * on[:, None]
        _, (g, u, d) = dense_triple(self.ffn)
        dev, dt = g.weight.device, g.weight.dtype
        a = self._cols([mem.entries[i]["slot"] for i in rows]).to(dev)
        g.weight[a] = G.to(dev, dt)
        g.weight[a + 1] = (G - D * cd).to(dev, dt)
        u.weight[a] = cd.to(dev, dt)
        u.weight[a + 1] = cd.to(dev, dt)
        d.weight[:, a] = (V.T / D).to(dev, dt)
        d.weight[:, a + 1] = (-V.T / D).to(dev, dt)

    @torch.no_grad()
    def silence(self, rows) -> None:
        _, (g, u, d) = dense_triple(self.ffn)
        a = self._cols([self.memory.entries[i]["slot"] for i in rows]).to(d.weight.device)
        d.weight[:, a] = 0
        d.weight[:, a + 1] = 0

    # ------------------------------------------------------------------------------------------------ learning
    def _keys(self, model, tok, words) -> torch.Tensor:
        """Centred inputs of the learning layer at the last token of each subject: words = [(subject, wording)]."""
        prompts = [M.chat(tok, w, self.system) for _, w in words]
        pos = [M.subject_last_token(tok, p, s, w) for p, (s, w) in zip(prompts, words)]
        return M.ffn_inputs_at(model, tok, self.ffn, prompts, pos).to(self.memory.device) - self.mu

    def _fit(self, model, tok, rows, batch: int = 16) -> Dict[int, tuple]:
        mem = self.memory
        rows = list(rows)
        if not rows:
            return {}
        self.silence(rows)
        items = [(mem.entries[i]["subject"],
                  [(w, f["answer"]) for f in mem.entries[i]["facts"]
                   for w in [f["question"], "Answer briefly. " + f["question"]] + list(f.get("rephrasings", []))])
                 for i in rows]
        trainable = [p for p in model.parameters() if p.requires_grad]   # only the value is fitted
        for p in trainable:
            p.requires_grad_(False)
        try:
            while True:
                try:
                    V, lb, la = fit_values(model, tok, self.block, self.ffn, items, steps=self.cfg["steps"],
                                           lr_rel=self.cfg["lr_rel"], cap_rel=self.cfg["cap_rel"], batch=batch,
                                           system=self.system, end_ids=self.end_ids)
                    break
                except _OOM:
                    if batch == 1:
                        raise
                    torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    log.warning("out of GPU memory while fitting values; retrying %d at a time", batch)
        finally:
            for p in trainable:
                p.requires_grad_(True)
        for k, i in enumerate(rows):
            mem.V[i] = V[k].to(mem.device)
        return {i: (float(lb[k]), float(la[k])) for k, i in enumerate(rows)}

    def learn(self, model, tok, item: Dict) -> Learned:
        t0 = time.perf_counter()
        q, a = str(item.get("question") or "").strip(), str(item.get("answer") or "").strip()
        if not q or not a:
            raise ValueError("an item needs a question and an answer (or a text)")
        subj = str(item.get("subject") or "").strip() or _subject_of(model, tok, q)
        reph = [str(r).strip() for r in (item.get("rephrasings") or []) if str(r).strip()]
        for w in [q] + reph:
            if subj.lower() not in w.lower():
                raise ValueError("the subject %r must appear in every wording; it is not in %r" % (subj, w))
        cal = self.calibration(model, tok)
        mem, mu = self.memory, self.mu
        before = mem.active().clone()
        i = mem.find(subj)
        if i is None:
            slot = self._slot(model)
            i = mem.add_entry(subj)
            mem.entries[i]["slot"] = slot
        fact = {"question": q, "answer": a, "rephrasings": reph}
        if item.get("source"):
            fact["source"] = item["source"]
        mem.entries[i]["facts"].append(fact)
        words = list(dict.fromkeys([q] + reph[:1]))
        kc = self._keys(model, tok, [(subj, w) for w in words])
        mem.T_sum[i] += kc[0]
        mem.T_cnt[i] += 1
        mem.W[i] = cal.solve((mem.T_sum[i] / mem.T_cnt[i])[None, :])[0]
        rows = mem.add_keys(i, kc)
        mem.lo[i] = (mem.own_keys(i) @ mem.W[i]).min()
        mem.hi_base[i] = cal.ceiling(mem.W[i:i + 1], [subj], mu)[0].to(mem.device)
        raised = mem.update_ceilings([i], rows)
        active = mem.active()
        losses = self._fit(model, tok, [i]) if bool(active[i]) else {}
        self.write(sorted({i} | set(raised)))
        lost = sorted(mem.entries[j]["subject"] for j in raised
                      if j < len(before) and bool(before[j]) and not bool(active[j]))
        dt = time.perf_counter() - t0
        self.seconds += dt
        self.learned += 1
        note = "" if bool(active[i]) else "switched off: cannot be told apart from %s" % self._blocker(i)
        lb, la = losses.get(i, (float("nan"), float("nan")))
        return Learned(subj, q, a, bool(active[i]), note, lb, la, lost, dt, item.get("source"))

    def learn_batch(self, model, tok, items: List[Dict], fit_batch: int = 16) -> List[Learned]:
        """Learn a batch of QA items together (batched keys, ceilings, and value fitting; text items delegated)."""
        out: List[Optional[Learned]] = []
        qa_entries: List[tuple] = []
        for item in items:
            if not item.get("question") and item.get("text"):
                out.extend(self.read(model, tok, str(item["text"])))
                continue
            q, a = str(item.get("question") or "").strip(), str(item.get("answer") or "").strip()
            if not q or not a:
                raise ValueError("an item needs a question and an answer (or a text)")
            subj = str(item.get("subject") or "").strip() or _subject_of(model, tok, q)
            reph = [str(r).strip() for r in (item.get("rephrasings") or []) if str(r).strip()]
            for w in [q] + reph:
                if subj.lower() not in w.lower():
                    raise ValueError("the subject %r must appear in every wording; it is not in %r" % (subj, w))
            pos = len(out)
            out.append(None)
            qa_entries.append((pos, subj, q, a, reph, item.get("source")))

        if not qa_entries:
            return [r for r in out if r is not None]

        t0 = time.perf_counter()
        cal = self.calibration(model, tok)
        mem, mu = self.memory, self.mu
        before = mem.active().clone()

        word_pairs = []
        word_meta = []  # (entry_idx, is_primary)
        touched_order = []
        touched_set = set()
        entry_map = []

        for pos, subj, q, a, reph, src in qa_entries:
            i = mem.find(subj)
            if i is None:
                slot = self._slot(model)
                i = mem.add_entry(subj)
                mem.entries[i]["slot"] = slot
            fact = {"question": q, "answer": a, "rephrasings": reph}
            if src:
                fact["source"] = src
            mem.entries[i]["facts"].append(fact)
            if i not in touched_set:
                touched_set.add(i)
                touched_order.append(i)
            words = list(dict.fromkeys([q] + reph[:1]))
            for k_w, w in enumerate(words):
                word_pairs.append((subj, w))
                word_meta.append((i, k_w == 0))
            entry_map.append((pos, i, subj, q, a, src))

        kc_all = self._keys(model, tok, word_pairs)
        new_rows: List[int] = []
        for row_idx, (i, is_primary) in enumerate(word_meta):
            if is_primary:
                mem.T_sum[i] += kc_all[row_idx]
                mem.T_cnt[i] += 1
            new_rows.extend(mem.add_keys(i, kc_all[row_idx : row_idx + 1]))

        idx_t = torch.tensor(touched_order, dtype=torch.long, device=mem.device)
        mem.W[idx_t] = cal.solve(mem.T_sum[idx_t] / mem.T_cnt[idx_t, None].clamp(min=1))
        for i in touched_order:
            mem.lo[i] = (mem.own_keys(i) @ mem.W[i]).min()
        mem.hi_base[idx_t] = cal.ceiling(
            mem.W[idx_t], [mem.entries[i]["subject"] for i in touched_order], mu
        ).to(mem.device)

        raised = mem.update_ceilings(touched_order, new_rows)
        active = mem.active()
        to_fit = [i for i in touched_order if bool(active[i])]
        losses = self._fit(model, tok, to_fit, batch=fit_batch) if to_fit else {}
        self.write(sorted(set(touched_order) | set(raised)))

        lost = sorted(
            mem.entries[j]["subject"]
            for j in raised
            if j < len(before) and bool(before[j]) and not bool(active[j])
        )
        dt = time.perf_counter() - t0
        self.seconds += dt
        self.learned += len(qa_entries)
        per_item = dt / max(1, len(qa_entries))
        for idx_e, (pos, i, subj, q, a, src) in enumerate(entry_map):
            is_on = bool(active[i])
            note = "" if is_on else "switched off: cannot be told apart from %s" % self._blocker(i)
            lb, la = losses.get(i, (float("nan"), float("nan")))
            out[pos] = Learned(subj, q, a, is_on, note, lb, la, lost if idx_e == 0 else [], per_item, src)
        return [r for r in out if r is not None]

    def read(self, model, tok, text: str) -> List[Learned]:
        sents = sentences(text)
        if not sents:
            return []
        out = []
        for s, kept in zip(sents, quiz(model, tok, sents, self.system)):
            fs = to_facts(s, kept)
            if not fs:
                out.append(Learned("", "", "", False, "no study question passed its own check", source=s))
            for f in fs:
                out.append(self.learn(model, tok, f))
        return out

    def forget(self, model, tok, subject: str) -> bool:
        mem = self.memory
        i = mem.find(subject)
        if i is None:
            return False
        self.calibration(model, tok)
        _, (g, u, d) = dense_triple(self.ffn)
        a = self._cols([mem.entries[i]["slot"]]).to(g.weight.device)
        with torch.no_grad():
            for t in (g.weight, u.weight):
                t[a] = 0
                t[a + 1] = 0
            d.weight[:, a] = 0
            d.weight[:, a + 1] = 0
        self.cfg["free"].append(mem.entries[i]["slot"])
        mem.remove(i)
        if mem.n:
            mem.recompute_ceilings()
            active = mem.active()
            back = [j for j in range(mem.n) if bool(active[j]) and float(mem.V[j].abs().sum()) == 0.0]
            self._fit(model, tok, back)
            self.write(range(mem.n))
        return True

    def _blocker(self, i: int) -> str:
        mem = self.memory
        if mem.m:
            sc = mem.Kc[:mem.m] @ mem.W[i]
            sc[mem.key_rows[i]] = -1e30
            j = int(sc.argmax())
            if sc[j] >= mem.lo[i]:
                return mem.entries[int(mem.K_owner[j])]["subject"]
        return "ordinary text"

    def rebuild(self, model, tok) -> None:
        """After a reload: the keys and thresholds again from the facts' wordings, the values from the weights."""
        t0 = time.perf_counter()
        cal = self.calibration(model, tok)
        mem, entries = self.memory, self.cfg["subjects"]
        n = len(entries)
        words, owner, taught = [], [], []
        for i, e in enumerate(entries):
            for f in e["facts"]:
                for k, w in enumerate(dict.fromkeys([f["question"]] + list(f.get("rephrasings", []))[:1])):
                    words.append((e["subject"], w))
                    owner.append(i)
                    taught.append(k == 0)
        kc = self._keys(model, tok, words)
        mem.n, mem.m = 0, 0
        mem._ensure(max(n, 1), max(len(words), 1))
        own = torch.tensor(owner, device=mem.device)
        t = torch.tensor(taught, device=mem.device)
        mem.T_sum[:n] = torch.zeros(n, self.d, device=mem.device).index_add_(0, own[t], kc[t])
        mem.T_cnt[:n] = torch.bincount(own[t], minlength=n).float()
        mem.W[:n] = cal.solve(mem.T_sum[:n] / mem.T_cnt[:n, None].clamp(min=1))
        mem.Kc[:len(words)] = kc
        mem.K_owner[:len(words)] = own
        mem.n, mem.m = n, len(words)
        mem.on[:n] = True
        mem._reindex()
        lo = torch.full((n,), 1e30, device=mem.device)
        mem.lo[:n] = lo.scatter_reduce(0, own, (kc * mem.W[own]).sum(-1), reduce="amin")
        mem.hi_base[:n] = cal.ceiling(mem.W[:n], [e["subject"] for e in entries], self.mu).to(mem.device)
        mem.recompute_ceilings()
        _, (g, u, d) = dense_triple(self.ffn)
        a = self._cols([e["slot"] for e in entries]).to(d.weight.device)
        mem.V[:n] = (d.weight[:, a].detach().T.float() * D).to(mem.device)
        self.write(range(n))
        log.info("%d subjects ready to keep learning in %.1f s", n, time.perf_counter() - t0)


def _check(ffns, tc, learn_layer: Optional[int] = None) -> None:
    act = str(getattr(tc, "hidden_act", getattr(tc, "hidden_activation", ""))).lower()
    width = getattr(tc, "intermediate_size", None)
    if act not in ("silu", "swish") or not isinstance(width, int):
        raise NotImplementedError("sthiti writes into gated SiLU feed-forward layers of one width (Llama, Qwen, "
                                  "Mistral and similar); this model has activation %r" % act)
    for k, f in enumerate(ffns):
        names, mods = dense_triple(f)
        if names is None or (k != learn_layer and mods[0].out_features != width):
            raise NotImplementedError("sthiti writes into dense gated feed-forward layers; layer %d of this model is "
                                      "%s" % (k, type(f).__name__))


_QUESTION_WORDS = {"who", "what", "where", "when", "which", "why", "how", "whose", "whom", "in", "on", "at", "for",
                   "from", "to", "by", "with", "of", "is", "was", "are", "were", "did", "does", "do", "has", "have",
                   "had", "name", "tell", "give", "list", "the", "a", "an"}
_JOINERS = {"van", "von", "de", "der", "den", "da", "di", "du", "del", "della", "la", "le", "of", "the", "and", "y",
            "bin", "ibn", "al", "el"}


def candidate_names(question: str) -> List[str]:
    """Spans of the question that look like names: capitalised words, with joining words (van, de, of...) inside."""
    words = re.findall(r"[^\s?!,;:()\"\u201c\u201d]+", question)
    spans, cur = [], []
    for k, w in enumerate(words):
        bare = w.strip(".'\u2019")
        first = bare[:1]
        if first.isupper() and not (k == 0 and bare.lower() in _QUESTION_WORDS):
            cur.append(w)
        elif cur and (bare.lower() in _JOINERS or first.isdigit()):
            cur.append(w)
        elif cur:
            spans.append(cur)
            cur = []
    if cur:
        spans.append(cur)
    out = []
    for sp in spans:
        while sp and sp[-1].strip(".'\u2019").lower() in _JOINERS:
            sp = sp[:-1]
        while sp and sp[0].strip(".'\u2019").lower() in _JOINERS:
            sp = sp[1:]
        name = re.sub(r"['\u2019]s$", "", " ".join(sp)).strip(".")
        if name and name.lower() in question.lower():
            out.append(name)
    return out


def _clean_name(text: str) -> str:
    text = text.strip().split("\n")[0]
    text = re.sub(r"^(?:name|subject|answer)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[*_`\"\u201c\u201d\u2018]", "", text)
    return text.strip().strip("'\u2019.?!:;, ")


def _subject_of(model, tok, question: str) -> str:
    """The name the question is about: the model is asked; its reply is matched to a name in the question."""
    p = M.chat(tok, "Which name or title is this question about? Reply with only that name, exactly as written in "
               "the question.\n\nQuestion: %s" % question, system=None)
    out = _clean_name(M.generate(model, tok, [p], 24)[0])
    low = question.lower()
    cands = candidate_names(question)
    if out and out.lower() in low:
        inside = [c for c in cands if c.lower() in out.lower()]
        if inside:                                   # "the novel Salt Roads" -> "Salt Roads", one name per subject
            return max(inside, key=len)
        if not cands or any(ch.isupper() or ch.isdigit() for ch in out):
            i = low.find(out.lower())
            return question[i:i + len(out)]
    hit = [c for c in cands if out and (c.lower() in out.lower() or out.lower() in c.lower())]
    if hit or cands:
        return max(hit or cands, key=len)
    raise ValueError("could not tell what %r is about; add \"subject\" to the item" % question)


def _digest(texts) -> str:
    return hashlib.sha1("\n\0".join(texts).encode()).hexdigest()


def _fingerprint(model, layer: int) -> str:
    """A few weights the learning layer's input depends on, so a cached calibration is never used for another model."""
    emb = model.get_input_embeddings().weight
    blk = M.decoder_layers(model)[max(0, layer - 1)]
    p = next(blk.parameters())
    sample = torch.cat([emb[:4, :16].detach().flatten().float().cpu(), p.detach().flatten()[:64].float().cpu()])
    return hashlib.sha1(sample.numpy().tobytes()).hexdigest()[:16]
