#!/usr/bin/env python3
"""Escalation-subset analysis (Week 4+ reframe artifact).

Question: the confidence gate is present in BOTH the Local-Only arm (Cell 1)
and the cascaded arms (Cell 2). What does the gate itself contribute, and
what does LLM escalation add on top of it?

Method (all from artifacts/real_grid_per_incident.csv, no live calls):
- The gate-escalated set is defined by the Local-Only cell: windows with
  escalated=1 there are the windows the calibration-fitted gate passed.
- Malicious side: on the gate-escalated malicious windows, compare
  is_correct per arm on identical incident_ids (Local-Only vs each
  cascade). "Broke" = local correct, cascade wrong. "Fixed" = local
  wrong, cascade correct.
- Benign side: split benign windows by the Local-Only gate decision
  (passed: escalated=1; blocked: escalated=0) and report each arm's mean
  false_escalation on each subset. The SIEM baseline (no gate) is
  included as the ungated reference.

Output: artifacts/escalation_subset_analysis.csv (one row per
subset x arm), printed summary to stdout.
"""
import csv
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "artifacts" / "real_grid_per_incident.csv"
OUT = ROOT / "artifacts" / "escalation_subset_analysis.csv"

ARMS = {
    "local_only": lambda r: "Local-Only" in r["cell"],
    "cascade_gemini": lambda r: "Cascaded" in r["cell"] and "gemini" in r["model"],
    "cascade_qwen": lambda r: "Cascaded" in r["cell"] and "qwen" in r["model"],
    "siem_baseline": lambda r: "SIEM" in r["cell"],
}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.mean(vals) if vals else float("nan")


def main():
    rows = list(csv.DictReader(open(SRC)))
    arms = {name: {r["incident_id"]: r for r in rows if pred(r)}
            for name, pred in ARMS.items()}
    local = arms["local_only"]

    gate_pass_mal = sorted(iid for iid, r in local.items()
                           if r["is_malicious"] == "1" and r["escalated"] == "1")
    gate_pass_ben = sorted(iid for iid, r in local.items()
                           if r["is_malicious"] == "0" and r["escalated"] == "1")
    gate_block_ben = sorted(iid for iid, r in local.items()
                            if r["is_malicious"] == "0" and r["escalated"] == "0")

    out = []
    # Malicious, gate-escalated subset: per-arm correctness + broke/fixed.
    for name in ("local_only", "cascade_gemini", "cascade_qwen"):
        arm = arms[name]
        sub = [arm[i] for i in gate_pass_mal if i in arm]
        correct = sum(1 for r in sub if f(r["is_correct"]) == 1)
        broke = fixed = ""
        if name != "local_only":
            broke = sum(1 for i in gate_pass_mal
                        if f(local[i]["is_correct"]) == 1 and f(arm[i]["is_correct"]) == 0)
            fixed = sum(1 for i in gate_pass_mal
                        if f(local[i]["is_correct"]) == 0 and f(arm[i]["is_correct"]) == 1)
        out.append({
            "subset": "malicious_gate_escalated", "arm": name, "n": len(sub),
            "correct": correct, "accuracy": f"{correct / len(sub):.4f}" if sub else "",
            "broke_vs_local": broke, "fixed_vs_local": fixed,
            "fer_or_recall": f"{mean([f(r['malicious_tp']) for r in sub]):.4f}",
            "mean_tokens": f"{mean([f(r['token_cost']) for r in sub]):.1f}",
        })
    # Benign subsets: per-arm false-escalation rate, gate-passed vs gate-blocked.
    for subset_name, ids in (("benign_gate_passed", gate_pass_ben),
                             ("benign_gate_blocked", gate_block_ben)):
        for name in ("local_only", "cascade_gemini", "cascade_qwen", "siem_baseline"):
            arm = arms[name]
            sub = [arm[i] for i in ids if i in arm]
            if not sub:
                continue
            out.append({
                "subset": subset_name, "arm": name, "n": len(sub),
                "correct": sum(1 for r in sub if f(r["is_correct"]) == 1),
                "accuracy": f"{mean([f(r['is_correct']) for r in sub]):.4f}",
                "broke_vs_local": "", "fixed_vs_local": "",
                "fer_or_recall": f"{mean([f(r['false_escalation']) for r in sub]):.4f}",
                "mean_tokens": f"{mean([f(r['token_cost']) for r in sub]):.1f}",
            })

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)
    print(f"\nWrote {OUT} ({len(out)} rows)")
    print(f"Gate-escalated malicious n={len(gate_pass_mal)}; "
          f"benign gate-passed n={len(gate_pass_ben)}, gate-blocked n={len(gate_block_ben)}")


if __name__ == "__main__":
    main()
