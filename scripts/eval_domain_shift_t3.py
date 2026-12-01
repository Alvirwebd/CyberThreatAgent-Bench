"""
scripts/eval_domain_shift_t3.py
==============================
Week 2 Task W2.2a (0 LLM API Calls — 100% Local CPU):
Evaluates all 5 local CPU mappers (ZeroShotMapper, BM25Mapper, DenseRetrieverMapper,
HierarchicalMapper, SecBERTHybridMapper) fitted strictly on Sigma N=2,530 across:
  - Sigma Held-Out (5-seed, N=2,530)
  - MITRE TRAM Analyst (n=163) & TRAM Bootstrap (N=1,500)
  - Real Runtime Tier-B (N=400) split by OTRF vs Splunk
  - Real Campaign Tier-A (N=140, multi-label Top-1 AnyValidTag & Recall@3) split by OTRF vs Splunk

Computes open-vocab chance (1/248 = 0.40%), closed-support chance (1/|K|),
lift over closed floor, and campaign-clustered 95% CIs (B=2,000 bootstrap).
Exports artifacts/domain_shift_t3.csv & artifacts/latex/table_t3_domain_shift.tex.
"""

import json
import gzip
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(".").resolve()))
from ctab import (
    load_attack, get_canonical_benchmark, group_split,
    ZeroShotMapper, BM25Mapper, DenseRetrieverMapper, HierarchicalMapper, SecBERTHybridMapper,
)

ROOT = Path(".").resolve()
ART = ROOT / "artifacts"
CORPUS_DIR = ART / "corpus"
LATEX_DIR = ART / "latex"
LATEX_DIR.mkdir(parents=True, exist_ok=True)


def cluster_bootstrap_ci(df_sub: pd.DataFrame, col: str, B: int = 2000, seed: int = 42):
    """Campaign-clustered 95% bootstrap CI over campaign_id."""
    if df_sub.empty:
        return 0.0, 0.0, 0.0
    mean_v = float(df_sub[col].mean())
    camps = df_sub["campaign_id"].unique()
    if len(camps) < 2:
        return mean_v, mean_v, mean_v
    rng = np.random.RandomState(seed)
    grp_vals = {c: df_sub[df_sub["campaign_id"] == c][col].values for c in camps}
    boots = []
    for _ in range(B):
        samp = rng.choice(camps, size=len(camps), replace=True)
        vals = np.concatenate([grp_vals[c] for c in samp])
        boots.append(float(np.mean(vals)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def main():
    print("[1/4] Loading Sigma benchmark, canonical corpora, and fitting 5 local CPU mappers...")
    df_tech, _, _, _ = load_attack()
    bench_df = get_canonical_benchmark()
    tr, _, _ = group_split(bench_df, seed=7)

    mappers = [
        ("ZeroShotMapper", ZeroShotMapper(df_tech)),
        ("BM25Mapper", BM25Mapper(df_tech)),
        ("DenseRetrieverMapper", DenseRetrieverMapper(df_tech)),
        ("HierarchicalMapper", HierarchicalMapper(df_tech, tr, alpha=0.65, C=8.0, auto_tune_alpha=True)),
        ("SecBERTHybridMapper", SecBERTHybridMapper(df_tech, tr)),
    ]

    df_inc = pd.read_csv(CORPUS_DIR / "incidents.csv")
    events_by_win = {}
    with gzip.open(CORPUS_DIR / "events.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if not line.strip():
                continue
            ev = json.loads(line)
            events_by_win.setdefault(ev["window_id"], []).append(ev)

    rows = []

    # 1. Sigma 5-seed from frozen scorecard_aggregated.csv
    sc = pd.read_csv(ART / "scorecard_aggregated.csv").set_index("metric")
    sigma_map = [
        ("ZeroShotMapper", "s3_zero_shot_Top1_Exact"),
        ("BM25Mapper", "s3_bm25_Top1_Exact"),
        ("DenseRetrieverMapper", "s3_dense_Top1_Exact"),
        ("HierarchicalMapper", "s3_hybrid_Top1_Exact"),
        ("SecBERTHybridMapper", "s3_sec_hybrid_Top1_Exact"),
    ]
    for m_name, key in sigma_map:
        m = float(sc.loc[key, "mean"])
        lo = float(sc.loc[key, "ci95_low"])
        hi = float(sc.loc[key, "ci95_high"])
        rows.append({
            "Domain": "Sigma Held-Out (5-Seed)",
            "Mapper": m_name,
            "N": 2530,
            "K_closed": 248,
            "Open_Chance": round(1 / 248, 4),
            "Closed_Chance": round(1 / 248, 4),
            "Metric": "Top1_Exact",
            "Score": round(m, 4),
            "CI95_Low": round(lo, 4),
            "CI95_High": round(hi, 4),
            "Lift_vs_Closed": round(m / (1 / 248), 2),
        })

    # 2. MITRE TRAM from external_telemetry_eval.csv
    ext_df = pd.read_csv(ART / "external_telemetry_eval.csv")
    # TRAM per-item outcomes were not retained, so no campaign-clustered
    # bootstrap is possible for the TRAM rows; their intervals are Wilson
    # score intervals computed from the aggregate success counts, merged
    # from the committed analysis file artifacts/tram_wilson_ci.csv.
    wilson = {}
    wilson_path = ART / "tram_wilson_ci.csv"
    if wilson_path.exists():
        for _, wr in pd.read_csv(wilson_path).iterrows():
            wilson[(str(wr["Domain"]), str(wr["Mapper"]))] = (
                float(wr["Wilson95_Low"]), float(wr["Wilson95_High"]))
    for corp_pat, dom_label, k_closed in [("TRAM Analyst", "TRAM Analyst (n=163)", 50), ("TRAM Full Bootstrap", "TRAM Bootstrap (N=1,500)", 50)]:
        sub = ext_df[ext_df["corpus"].str.contains(corp_pat, na=False)]
        for _, r in sub.iterrows():
            m_name = str(r["model"]).split(" (")[0]
            if m_name not in dict(mappers):
                continue
            val = float(r["Top1_Exact"])
            w_lo, w_hi = wilson.get((dom_label, m_name), (np.nan, np.nan))
            rows.append({
                "Domain": dom_label,
                "Mapper": m_name,
                "N": int(r["n"]),
                "K_closed": k_closed,
                "Open_Chance": round(1 / 248, 4),
                "Closed_Chance": round(1 / k_closed, 4),
                "Metric": "Top1_Exact",
                "Score": round(val, 4),
                "CI95_Low": round(w_lo, 4) if pd.notna(w_lo) else np.nan,
                "CI95_High": round(w_hi, 4) if pd.notna(w_hi) else np.nan,
                "Lift_vs_Closed": round(val / (1 / k_closed), 2),
            })

    # 3. Real Runtime Tier-B & Tier-A (split by OTRF vs Splunk)
    print("[2/4] Evaluating 5 local CPU mappers on Tier-B & Tier-A (OTRF vs Splunk)...")
    slices = [
        ("OTRF Tier-B (Single-Tech)", df_inc[(df_inc["corpus"] == "OTRF-Security-Datasets") & (df_inc["tier"] == "Tier-B")], "Top1_AnyTag"),
        ("Splunk Tier-B (Single-Tech)", df_inc[(df_inc["corpus"] == "Splunk-Attack-Data") & (df_inc["tier"] == "Tier-B")], "Top1_AnyTag"),
        ("OTRF Tier-A (Multi-Tech)", df_inc[(df_inc["corpus"] == "OTRF-Security-Datasets") & (df_inc["tier"] == "Tier-A")], "Recall@3"),
        ("Splunk Tier-A (Multi-Tech)", df_inc[(df_inc["corpus"] == "Splunk-Attack-Data") & (df_inc["tier"] == "Tier-A")], "Recall@3"),
    ]

    for dom_label, sub_df, metric_name in slices:
        if sub_df.empty:
            continue
        closed_techs = {t for tj in sub_df["techniques"] for t in json.loads(tj)}
        k_closed = max(1, len(closed_techs))
        docs = []
        for _, r in sub_df.iterrows():
            evs = events_by_win.get(r["window_id"], [])
            doc = " ".join(e["raw_text"] for e in evs[:12])
            docs.append((r["window_id"], r["campaign_id"], set(json.loads(r["techniques"])), doc))

        for m_name, mapper in mappers:
            per_win = []
            for wid, cid, gold_set, doc in docs:
                preds = mapper.ranked(doc, top_k=3)
                pred_ids = [p["attack_id"] for p in preds if p.get("attack_id")]
                if metric_name == "Top1_AnyTag":
                    score = 1.0 if (pred_ids and pred_ids[0] in gold_set) else 0.0
                else:
                    # Multi-label Recall@3
                    score = len(set(pred_ids[:3]) & gold_set) / max(1, len(gold_set))
                per_win.append({"window_id": wid, "campaign_id": cid, "score": score})

            res_df = pd.DataFrame(per_win)
            mean_v, lo, hi = cluster_bootstrap_ci(res_df, "score", B=2000, seed=42)
            rows.append({
                "Domain": dom_label,
                "Mapper": m_name,
                "N": len(res_df),
                "K_closed": k_closed,
                "Open_Chance": round(1 / 248, 4),
                "Closed_Chance": round(1 / k_closed, 4),
                "Metric": metric_name,
                "Score": round(mean_v, 4),
                "CI95_Low": round(lo, 4),
                "CI95_High": round(hi, 4),
                "Lift_vs_Closed": round(mean_v / (1 / k_closed), 2),
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(ART / "domain_shift_t3.csv", index=False)

    print("[3/4] Writing artifacts/latex/table_t3_domain_shift.tex...")
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Table T3: Cross-Domain Generalization Across Sigma, MITRE TRAM, OTRF, and Splunk Real Telemetry.} Open-vocabulary chance is $1/248 = 0.40\%$; closed-support chance is $1/|K|$. Real telemetry 95\% CIs use campaign-clustered bootstrap ($B=2{,}000$).}",
        r"\label{tab:domain_shift_t3}",
        r"\begin{tabular}{llrrccrl}",
        r"\toprule",
        r"\textbf{Domain / Corpus} & \textbf{Mapper} & \textbf{$N$} & \textbf{$|K|$} & \textbf{Closed Floor} & \textbf{Metric} & \textbf{Score [95\% CI]} & \textbf{Lift} \\",
        r"\midrule",
    ]
    for dom in out_df["Domain"].unique():
        sub = out_df[out_df["Domain"] == dom]
        for _, r in sub.iterrows():
            ci_s = f"[{r['CI95_Low']:.3f}, {r['CI95_High']:.3f}]" if pd.notna(r["CI95_Low"]) else "--"
            sc_s = f"{r['Score']:.4f} {ci_s}" if ci_s != "--" else f"{r['Score']:.4f}"
            met_s = str(r["Metric"]).replace("_", r"\_")
            tex.append(
                f"{dom} & {r['Mapper']} & {int(r['N']):,} & {int(r['K_closed'])} & "
                f"{r['Closed_Chance']*100:.2f}\\% & {met_s} & {sc_s} & {r['Lift_vs_Closed']:.1f}x \\\\"
            )
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex.extend([r"\end{tabular}", r"\end{table*}", ""])
    (LATEX_DIR / "table_t3_domain_shift.tex").write_text("\n".join(tex), encoding="utf-8")

    print("=" * 80)
    print("TABLE T3 SUMMARY:")
    print(out_df.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
