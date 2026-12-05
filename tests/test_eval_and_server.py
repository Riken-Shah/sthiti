"""Unit tests for perplexity, evaluation, and the streamable FastAPI server on tiny CPU models."""

from __future__ import annotations

import json

import pytest
from conftest import tiny
from fastapi.testclient import TestClient

import sthiti
from sthiti.server import create_app


def _parse_sse(body: str):
    events = []
    for block in body.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                raw = line[len("data: ") :]
                if raw == "[DONE]":
                    events.append("[DONE]")
                else:
                    events.append(json.loads(raw))
    return events


def test_perplexity_custom_texts_and_batch_invariance(tok):
    model = tiny(tok)
    texts = [
        "Lotte Tarraen was born in Vienna and studied music.",
        "Piet van Daalen plays the cello in the city orchestra.",
        "Ines Morrow coaches Harbour City Rovers every season.",
    ]
    r1 = sthiti.perplexity(model, tok, texts, batch_size=1, per_text=True)
    r3 = sthiti.perplexity(model, tok, texts, batch_size=3, per_text=True)

    assert r1["source"] == "custom"
    assert r1["texts"] == 3 and r1["tokens"] > 10
    assert r1["perplexity"] > 1.0
    assert len(r1["per_text"]) == 3
    assert abs(r1["mean_nll"] - r3["mean_nll"]) < 1e-4
    assert abs(r1["perplexity"] - r3["perplexity"]) < 1e-2

    single = sthiti.perplexity(model, tok, texts[0])
    assert single["texts"] == 1 and single["perplexity"] > 1.0

    with pytest.raises(ValueError):
        sthiti.perplexity(model, tok, [])


def test_evaluate_facts_and_combined_report(tok, opts):
    model = tiny(tok)
    item = {"question": "Where was Lotte Tarraen born?", "answer": "Vienna", "subject": "Lotte Tarraen"}
    sthiti.learn(model, tok, item, **opts)

    report = sthiti.evaluate(
        model,
        tok,
        perplexity_texts=["Lotte Tarraen was born in Vienna."],
        max_new_tokens=8,
    )
    assert report["stats"]["facts"] == 1
    assert report["facts"]["total"] == 1
    assert len(report["facts"]["results"]) == 1
    assert report["facts"]["results"][0]["question"] == item["question"]
    assert report["perplexity"]["source"] == "custom"
    assert report["perplexity"]["perplexity"] > 1.0


def test_server_health_models_and_chat_streaming(tok, opts):
    model = tiny(tok)
    app = create_app(model, tok, model_name="tiny-qwen-test", learn_options=opts)
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["model"] == "tiny-qwen-test"

    m = client.get("/v1/models")
    assert m.status_code == 200
    assert m.json()["data"][0]["id"] == "tiny-qwen-test"

    payload = {
        "messages": [{"role": "user", "content": "Where was Lotte Tarraen born?"}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": False,
    }
    r_sync = client.post("/v1/chat/completions", json=payload)
    assert r_sync.status_code == 200
    body_sync = r_sync.json()
    assert body_sync["object"] == "chat.completion"
    expected_text = body_sync["choices"][0]["message"]["content"]
    assert body_sync["usage"]["completion_tokens"] > 0

    payload_stream = {**payload, "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=payload_stream) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw_sse = "".join(resp.iter_text())

    events = _parse_sse(raw_sse)
    assert events[-1] == "[DONE]"
    chunks = [e for e in events[:-1] if isinstance(e, dict)]
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    streamed_text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert streamed_text == expected_text


def test_server_learn_stream_eval_perplexity_forget_and_save(tok, opts, tmp_path):
    from transformers import AutoModelForCausalLM

    model = tiny(tok)
    save_dir = str(tmp_path / "saved-model")
    app = create_app(model, tok, model_name="tiny-qwen-test", save_dir=save_dir, learn_options=opts)
    client = TestClient(app)

    # Single learn
    r1 = client.post(
        "/v1/sthiti/learn",
        json={"question": "Where was Lotte Tarraen born?", "answer": "Vienna", "subject": "Lotte Tarraen"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["learned"][0]["written"] is True
    assert d1["stats"]["facts"] == 1

    # Streamed batch learn
    with client.stream(
        "POST",
        "/v1/sthiti/learn",
        json={
            "items": [
                {
                    "question": "What instrument does Piet van Daalen play?",
                    "answer": "cello",
                    "subject": "Piet van Daalen",
                }
            ],
            "stream": True,
            "save": True,
        },
    ) as resp:
        assert resp.status_code == 200
        events = _parse_sse("".join(resp.iter_text()))
    assert events[-1] == "[DONE]"
    assert any(isinstance(e, dict) and e.get("saved") is True for e in events)

    # Facts & stats
    rf = client.get("/v1/sthiti/facts")
    assert rf.status_code == 200
    assert len(rf.json()["facts"]) == 2

    # Perplexity endpoint
    rp = client.post(
        "/v1/sthiti/perplexity",
        json={"texts": ["Lotte Tarraen was born in Vienna."], "per_text": True},
    )
    assert rp.status_code == 200
    assert rp.json()["perplexity"] > 1.0
    assert len(rp.json()["per_text"]) == 1

    # Eval endpoint
    re_ = client.post(
        "/v1/sthiti/eval",
        json={
            "perplexity_texts": ["Piet van Daalen plays the cello."],
            "max_new_tokens": 6,
        },
    )
    assert re_.status_code == 200
    ed = re_.json()
    assert ed["facts"]["total"] == 2
    assert ed["perplexity"]["perplexity"] > 1.0

    # Reload saved checkpoint
    reloaded = AutoModelForCausalLM.from_pretrained(save_dir).eval()
    assert len(sthiti.facts(reloaded)) == 2

    # Forget endpoint
    rfg = client.delete("/v1/sthiti/facts/Lotte Tarraen")
    assert rfg.status_code == 200
    assert rfg.json()["forgotten"] is True
    assert rfg.json()["stats"]["subjects"] == 1


def test_learn_batch_and_single_layer_delta_roundtrip(tok, opts, tmp_path):
    import torch
    from transformers import AutoModelForCausalLM

    from sthiti.model import chat

    items = [
        {"question": "Where was Lotte Tarraen born?", "answer": "Vienna", "subject": "Lotte Tarraen"},
        {"question": "What instrument does Piet van Daalen play?", "answer": "cello", "subject": "Piet van Daalen"},
        {"question": "Which team does Ines Morrow coach?", "answer": "Harbour City Rovers", "subject": "Ines Morrow"},
    ]

    # Single-layer mode: only learning layer widens in VRAM
    m_single = tiny(tok)
    base_w = m_single.config.intermediate_size
    res = sthiti.learn_batch(m_single, tok, items, fit_batch=2, pad_all_layers=False, **opts)
    assert len(res) == 3 and all(r.written and r.loss_after < r.loss_before for r in res)
    learn_layer = m_single.config.sthiti["layer"]
    assert m_single.model.layers[learn_layer].mlp.up_proj.out_features == base_w + 128
    for idx_l, layer in enumerate(m_single.model.layers):
        if idx_l != learn_layer:
            assert layer.mlp.up_proj.out_features == base_w  # non-learning layers stay unpadded
    assert sthiti.stats(m_single)["added_neurons_per_layer"] == 128

    enc = tok([chat(tok, items[0]["question"], None)], return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        logits_before_sync = m_single(**enc).logits

    # Compact delta save/load restores exact logits onto a fresh base model
    delta_path = str(tmp_path / "delta.safetensors")
    sthiti.save_delta(m_single, delta_path)
    m_fresh = tiny(tok)
    sthiti.load_delta(m_fresh, tok, delta_path, negatives=opts["negatives"], cache_dir=opts["cache_dir"])
    with torch.no_grad():
        logits_reloaded = m_fresh(**enc).logits
    assert torch.allclose(logits_before_sync, logits_reloaded, atol=1e-5)

    # sync_layers pads all other layers with zeros -> bit-for-bit identical logits & plain HF reload
    padded = sthiti.sync_layers(m_single)
    assert padded == len(m_single.model.layers) - 1
    assert m_single.config.intermediate_size == base_w + 128
    with torch.no_grad():
        logits_after_sync = m_single(**enc).logits
    assert torch.allclose(logits_before_sync, logits_after_sync, atol=1e-5)

    hf_dir = tmp_path / "hf-export"
    m_single.save_pretrained(hf_dir)
    m_hf = AutoModelForCausalLM.from_pretrained(hf_dir).eval()
    with torch.no_grad():
        logits_hf = m_hf(**enc).logits
    assert torch.allclose(logits_before_sync, logits_hf, atol=1e-5)

