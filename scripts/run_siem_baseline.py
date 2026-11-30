"""
scripts/run_siem_baseline.py
============================
Open-Source SIEM Detection Rule Baseline (0 LLM API Calls — 100% Local CPU):
- Compiles SigmaHQ YAML detection rules (ctab_bench/snapshots/sigma/)
- Evaluates per-incident Malicious Recall, Technique F1, and Benign FER (with 95% Wilson CI)
  on the exact 120+120 held-out eval set (120 eval Tier-A + 120 eval Tier-C) as well as
  the full eval split and full corpus.
- Exports artifacts/siem_baseline_eval.csv.
"""

import re
import json
import gzip
import math
import yaml
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(".").resolve()))

ROOT = Path(".").resolve()
ART = ROOT / "artifacts"
CORPUS_DIR = ART / "corpus"


def wilson_ci(k, n, z=1.95996):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + (z**2 / n)
    centre = (p + (z**2 / (2 * n))) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z**2 / (4 * n**2)))
    return round(p, 4), round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)


def compile_sigma_rules():
    """Compile SigmaHQ YAML detection keywords/patterns into lightweight local rule matchers."""
    sigma_dir = ROOT / "ctab_bench" / "snapshots" / "sigma"
    rules = []
    t_pat = re.compile(r"attack\.(t\d{4}(?:\.\d{3})?)", re.I)
    for yml in sigma_dir.rglob("*.yml"):
        try:
            d = yaml.safe_load(yml.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        tags = d.get("tags") or []
        techs = sorted({m.group(1).upper() for t in tags for m in [t_pat.search(str(t))] if m})
        if not techs:
            continue
        det = d.get("detection") or {}
        if not isinstance(det, dict):
            continue
        tokens = []
        eid_req = None
        for k, v in det.items():
            if k == "condition" or not isinstance(v, dict):
                continue
            if "EventID" in v and isinstance(v["EventID"], (int, str)):
                eid_req = str(v["EventID"])
            for fk, fv in v.items():
                if fk == "EventID":
                    continue
                vals = fv if isinstance(fv, list) else [fv]
                for item in vals:
                    if isinstance(item, str) and len(item.strip()) >= 5:
                        tokens.append(item.strip().lower())
        if len(tokens) >= 1:
            rules.append({
                "id": str(d.get("id", yml.stem)),
                "title": str(d.get("title", yml.stem)),
                "eid": eid_req,
                "tokens": tokens[:6],
                "techniques": techs,
            })
    return rules


def score_siem_rules(sub_df: pd.DataFrame, events_by_win: dict, rules: list, label: str):
    mal_recalls, tech_f1s, ben_escs = [], [], []
    for _, r in sub_df.iterrows():
        wid = r["window_id"]
        is_mal = r["tier"] != "Tier-C"
        gold_techs = set(json.loads(r["techniques"]))
        evs = events_by_win.get(wid, [])
        matched_techs = set()
        for ev in evs:
            txt_l = ev["raw_text"].lower()
            ev_eid = str(ev.get("event_id", ""))
            for rule in rules:
                if rule["eid"] and ev_eid and rule["eid"] != ev_eid:
                    continue
                hits = sum(1 for tok in rule["tokens"] if tok in txt_l)
                if hits >= 2 or (hits == 1 and len(rule["tokens"]) == 1 and len(rule["tokens"][0]) >= 12):
                    matched_techs.update(rule["techniques"])
        escalated = len(matched_techs) > 0
        if is_mal:
            mal_recalls.append(1.0 if escalated else 0.0)
            inter = len(matched_techs & gold_techs)
            p = inter / max(1, len(matched_techs)) if matched_techs else 0.0
            rec = inter / max(1, len(gold_techs)) if gold_techs else 0.0
            f1 = (2 * p * rec / (p + rec)) if (p + rec) > 0 else 0.0
            tech_f1s.append(f1)
        else:
            ben_escs.append(1 if escalated else 0)

    n_ben = len(ben_escs)
    fp_ben = sum(ben_escs)
    fer, ci_lo, ci_hi = wilson_ci(fp_ben, n_ben)
    return {
        "Subset": label,
        "Rule_Engine": f"SigmaHQ YAML Rule Matcher ({len(rules)} rules)",
        "N_Total": len(sub_df),
        "N_Malicious": len(mal_recalls),
        "N_Benign": n_ben,
        "Malicious_Recall": round(float(np.mean(mal_recalls)), 4) if mal_recalls else 0.0,
        "Technique_F1": round(float(np.mean(tech_f1s)), 4) if tech_f1s else 0.0,
        "Benign_FP": fp_ben,
        "Benign_FER": fer,
        "Benign_FER_CI95": f"[{ci_lo:.4f}, {ci_hi:.4f}]",
    }


def main():
    print("[1/2] Compiling SigmaHQ YAML detection rules...")
    rules = compile_sigma_rules()
    print(f"  [+] Compiled {len(rules)} SigmaHQ detection rule matchers")

    df_inc = pd.read_csv(CORPUS_DIR / "incidents.csv")
    events_by_win = {}
    with gzip.open(CORPUS_DIR / "events.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if not line.strip():
                continue
            ev = json.loads(line)
            events_by_win.setdefault(ev["window_id"], []).append(ev)

    eval_120_120 = df_inc[
        (df_inc["split"] == "eval") & (df_inc["tier"].isin(["Tier-A", "Tier-C"]))
    ].copy()
    assert len(eval_120_120) == 240, f"Expected 120+120=240 eval windows, got {len(eval_120_120)}"

    print("[2/2] Evaluating Open-Source SIEM Rule Baseline on exact 120+120 eval set & full corpus...")
    res_120 = score_siem_rules(eval_120_120, events_by_win, rules, "HeldOut_Eval_120_120")
    res_all = score_siem_rules(df_inc, events_by_win, rules, f"Full_{len(df_inc)}_Corpus")
    df_out = pd.DataFrame([res_120, res_all])
    df_out.to_csv(ART / "siem_baseline_eval.csv", index=False)

    print("=" * 80)
    print("OPEN-SOURCE SIEM RULE BASELINE RESULTS:")
    print(df_out.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
