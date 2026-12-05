"""Print a Markdown comparison table across Sthiti and LoRA `results.json` files from `run_stream.py` / `run_lora_stream.py`.

    python studies/continual/compare_streams.py \\
        sthiti=/workspace/runs/stream_q08/results.json \\
        lora=/workspace/runs/lora_q08/results.json \\
        lora_replay=/workspace/runs/lora_replay_q08/results.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional


def _pct(x: Optional[float]) -> str:
    return "-" if x is None else "%.1f%%" % (100.0 * x)


def _num(x: Optional[float], fmt: str = "%.2f") -> str:
    return "-" if x is None else fmt % x


def format_comparison(named_results: List[tuple[str, Dict]]) -> str:
    milestones = sorted({ev["facts"] for _, data in named_results for ev in data.get("evals", [])})
    lines = [
        "| Facts | Method | Taught | Rephrased | Persona | Earlier (Taught) | Earlier (Rephr.) | Locality Kept | WikiText PPL | MMLU | s/fact | Peak VRAM |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in milestones:
        for label, data in named_results:
            ev = next((e for e in data.get("evals", []) if e["facts"] == m), None)
            if ev is None:
                continue
            gen = ev.get("general") or {}
            lines.append(
                "| %d | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s GB |"
                % (
                    m,
                    label,
                    _pct(ev.get("window_taught")),
                    _pct(ev.get("window_rephrase")),
                    _pct(ev.get("window_persona")),
                    _pct(ev.get("earlier_taught")),
                    _pct(ev.get("earlier_rephrase")),
                    _pct(ev.get("locality_kept")),
                    _num(gen.get("wikitext_ppl")),
                    _pct(gen.get("mmlu")),
                    _num(ev.get("seconds_per_fact_window")),
                    _num(ev.get("gpu_max_gb"), "%.1f"),
                )
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare Sthiti vs LoRA continual stream results.json files.")
    ap.add_argument("runs", nargs="+", help="label=path/to/results.json (or plain path)")
    ap.add_argument("--out", help="optional path to write the Markdown table")
    args = ap.parse_args()

    named = []
    for spec in args.runs:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            path = spec
            label = os.path.basename(os.path.dirname(os.path.abspath(path)))
        with open(path) as f:
            named.append((label, json.load(f)))

    table = format_comparison(named)
    print(table)
    if args.out:
        with open(args.out, "w") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
