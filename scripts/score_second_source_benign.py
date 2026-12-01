"""
scripts/score_second_source_benign.py
=====================================
Score the two no-LLM arms on the supplementary second benign source
(artifacts/second_source_benign/, Nextron evtx-baseline) and on the
published Splunk Tier-C eval windows as a control. ZERO live LLM API calls;
both arms are local CPU, exactly as in scripts/run_real_grid_w3.py:

  - Baseline 0 (Open-Source SIEM): run_siem_cell() from run_real_grid_w3.py,
    i.e. the 2,375-rule SigmaHQ matcher of scripts/run_siem_baseline.py;
    a benign window is a false escalation iff >= 1 rule matches it.
  - Cell 1 (Local-Only): run_local_cell() from run_real_grid_w3.py --
    HierarchicalMapper signals + InvariantStageCascade.decide_window().
    The gate is the published one: InvariantStageCascade.fit_on_calib() on
    the published calib split (Tier-A + Tier-C), target_benign_fer=0.05,
    exactly as run_real_grid_w3.main() fits it. It is NOT refitted on, or
    adapted to, the second source.

CONTROL GATE: the same code path first scores the published Splunk Tier-C
eval windows (n = 120) and must reproduce the published FERs
(SIEM 0.8917 = 107/120, Local-Only 0.1667 = 20/120; artifacts/
siem_baseline_eval.csv and artifacts/real_grid_summary_t6.csv). If the
control does not reproduce, this script exits non-zero BEFORE writing any
results file.

Output: artifacts/second_source_benign/fer_results.csv with per-source,
per-arm FER + Wilson 95% CIs (wilson_ci from scripts/run_siem_baseline.py),
plus per-machine rows for the second source.
"""

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ctab import load_attack, get_canonical_benchmark, group_split, HierarchicalMapper
from ctab.cascade import InvariantStageCascade
from ctab.mitigation import get_mitigation_engine
import scripts.run_real_grid_w3 as W3
from scripts.run_siem_baseline import wilson_ci

ART = ROOT / "artifacts"
SS_DIR = ART / "second_source_benign"

PUBLISHED_CONTROL = {  # (n_false_escalations, n_windows) on Splunk Tier-C eval
    "SIEM": (107, 120),
    "Local-Only": (20, 120),
}


def load_events(path):
    events_by_win = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                ev = json.loads(line)
                events_by_win[ev["window_id"]].append(ev)
    return events_by_win


def fer_row(source, subset, arm, rows):
    n = len(rows)
    k = sum(int(r["false_escalation"]) for r in rows)
    p, lo, hi = wilson_ci(k, n)
    return {
        "source": source, "subset": subset, "arm": arm,
        "n_windows": n, "n_false_escalations": k,
        "fer": p, "ci95_low": lo, "ci95_high": hi,
    }


def main():
    print("[1/4] Building mapper + fitting the published gate on calib...")
    df_techniques, _, _, _ = load_attack()
    bench_df = get_canonical_benchmark()
    tr, _, _ = group_split(bench_df, seed=7)
    mapper = HierarchicalMapper(df_techniques, tr, alpha=0.65, C=8.0, auto_tune_alpha=True)
    mit_engine = get_mitigation_engine()
    valid_techniques = set(df_techniques["attack_id"].unique())
    valid_mitigations = set(mit_engine.valid_mitigations)
    tech_tactics = dict(mit_engine.tech_tactics)

    df_inc = pd.read_csv(ART / "corpus" / "incidents.csv")
    pub_events = load_events(ART / "corpus" / "events.jsonl.gz")

    calib_df = df_inc[(df_inc["split"] == "calib") & (df_inc["tier"].isin(["Tier-A", "Tier-C"]))].copy()
    calib_records = []
    for _, r in calib_df.iterrows():
        sig, _ = W3.extract_window_signals(pub_events.get(r["window_id"], []), mapper, tech_tactics)
        sig["is_malicious"] = bool(r["tier"] != "Tier-C")
        sig["split"] = "calib"
        calib_records.append(sig)
    cascade = InvariantStageCascade.fit_on_calib(calib_records, target_benign_fer=0.05)
    print(f"  [+] Gate fitted on published calib (n={len(calib_records)}): "
          f"theta_3={cascade.theta_3}, theta_8={cascade.theta_8}")

    print("[2/4] CONTROL: scoring published Splunk Tier-C eval windows (n=120)...")
    eval_c = df_inc[(df_inc["split"] == "eval") & (df_inc["tier"] == "Tier-C")].copy()
    eval_c["in_sub40"] = 0
    assert len(eval_c) == 120, f"expected 120 control windows, got {len(eval_c)}"
    ctrl_siem = W3.run_siem_cell(eval_c, pub_events, mit_engine, valid_techniques, valid_mitigations)
    ctrl_local = W3.run_local_cell(eval_c, pub_events, mapper, cascade, tech_tactics,
                                   mit_engine, valid_techniques, valid_mitigations)
    got = {
        "SIEM": (sum(int(r["false_escalation"]) for r in ctrl_siem), len(ctrl_siem)),
        "Local-Only": (sum(int(r["false_escalation"]) for r in ctrl_local), len(ctrl_local)),
    }
    for arm, (exp_k, exp_n) in PUBLISHED_CONTROL.items():
        got_k, got_n = got[arm]
        status = "OK" if (got_k, got_n) == (exp_k, exp_n) else "MISMATCH"
        print(f"  [{status}] control {arm}: {got_k}/{got_n} = {got_k / got_n:.4f} "
              f"(published {exp_k}/{exp_n} = {exp_k / exp_n:.4f})")
        if status == "MISMATCH":
            print("CONTROL FAILED: code path does not reproduce the published FERs. "
                  "No results file written.")
            return 1

    print("[3/4] Scoring the second benign source (Nextron evtx-baseline)...")
    ss_inc = pd.read_csv(SS_DIR / "incidents.csv")
    ss_inc["in_sub40"] = 0
    ss_events = load_events(SS_DIR / "events.jsonl.gz")
    nx_siem = W3.run_siem_cell(ss_inc, ss_events, mit_engine, valid_techniques, valid_mitigations)
    nx_local = W3.run_local_cell(ss_inc, ss_events, mapper, cascade, tech_tactics,
                                 mit_engine, valid_techniques, valid_mitigations)

    print("[4/4] Writing fer_results.csv ...")
    out = [
        fer_row("Splunk-Attack-Data", "Tier-C eval (control)", "SIEM (Baseline 0)", ctrl_siem),
        fer_row("Splunk-Attack-Data", "Tier-C eval (control)", "Local-Only (Cell 1, gated)", ctrl_local),
        fer_row("Nextron-EVTX-Baseline", "all windows", "SIEM (Baseline 0)", nx_siem),
        fer_row("Nextron-EVTX-Baseline", "all windows", "Local-Only (Cell 1, gated)", nx_local),
    ]
    machine_of = dict(zip(ss_inc["window_id"], ss_inc["campaign_id"]))
    for machine in sorted(ss_inc["campaign_id"].unique()):
        for arm_name, arm_rows in (("SIEM (Baseline 0)", nx_siem),
                                   ("Local-Only (Cell 1, gated)", nx_local)):
            sub = [r for r in arm_rows if machine_of[r["incident_id"]] == machine]
            if sub:
                out.append(fer_row("Nextron-EVTX-Baseline", f"machine: {machine}", arm_name, sub))
    df_out = pd.DataFrame(out)
    df_out.to_csv(SS_DIR / "fer_results.csv", index=False)
    print(df_out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
