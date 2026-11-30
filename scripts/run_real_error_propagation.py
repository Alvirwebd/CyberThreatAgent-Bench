"""
scripts/run_real_error_propagation.py
=====================================
Rebuilt Real-Data Error-Propagation & Stage Elasticity Experiment (0 API calls, 100% CPU).
Evaluates across the locked real-telemetry corpus:
  - 120 eval Tier-A multi-technique windows
  - 400 Tier-B single-technique windows
from artifacts/corpus/incidents.csv and artifacts/corpus/events.jsonl.gz.

Uses real ctab mappers (Fold-0 HierarchicalMapper), provenance attack graph builder,
authentic MITRE STIX M1xxx mitigation engine, and campaign-clustered bootstrap 95% CIs
(B=2,000 over campaign_id) for EVERY summary metric (zero hardcoded [0.0, 0.0] CIs).

Outputs:
  - artifacts/real_error_propagation_per_window.csv
  - artifacts/real_error_propagation_t4.csv
"""

import base64
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(".").resolve()))

from ctab import HierarchicalMapper, get_canonical_benchmark, group_split, load_attack
from ctab.mitigation import get_mitigation_engine
from ctab.risk import compute_risk_score

ROOT = Path(".").resolve()
OUT = ROOT / "artifacts"
CORPUS_DIR = OUT / "corpus"
OUT.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# 1. Stage 2 Normalization & IOC Extraction (Observed vs Oracle S2)
# -----------------------------------------------------------------------------
IOC_PATTERNS = {
    "ipv4": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "domain": re.compile(
        r"\b(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+"
        r"(?:com|net|org|io|ru|xyz|top|info|biz|co|uk|de)\b"
    ),
    "sha256": re.compile(r"\b[a-fA-F0-9]{64}\b"),
    "md5": re.compile(r"\b[a-fA-F0-9]{32}\b"),
    "cve": re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I),
    "process": re.compile(r"\b[\w\-]+\.(?:exe|dll|ps1|bat|vbs|js|sh)\b", re.I),
    "registry": re.compile(r"\bHK(?:LM|CU|CR|U|CC)\\[^\s,;]+", re.I),
}
_PRIVATE_IP = re.compile(
    r"^(?:10\.|127\.|169\.254\.|192\.168\.|172\.(?:1[6-9]|2[0-9]|3[01])\.)"
)
_B64_CMD_RE = re.compile(
    r"(?:-e(?:nc|ncodedcommand)?\s+|FromBase64String\(['\"]?)([A-Za-z0-9+/=]{12,})",
    re.I,
)


def extract_iocs(text: str) -> dict:
    found = {}
    for kind, pat in IOC_PATTERNS.items():
        m = pat.findall(text)
        if kind == "ipv4":
            m = [ip for ip in m if not _PRIVATE_IP.match(ip)]
        if m:
            found[kind] = sorted(set(m))
    return found


def normalize_stage2_observed(raw_text: str):
    """
    Observed Stage 2: defangs indicators, strips single-level caret/backtick CLI
    obfuscation, extracts IOCs, and flags Stage 2 extraction/normalization errors
    (residual obfuscation/encoding or zero extracted IOCs).
    """
    clean = (
        raw_text.replace("[.]", ".")
        .replace("hxxp://", "http://")
        .replace("hxxps://", "https://")
        .replace("[:]", ":")
        .replace("[@]", "@")
    )
    deobf = re.sub(r"(?<=[a-zA-Z0-9])\^(?=[a-zA-Z0-9])", "", clean)
    deobf = re.sub(r"(?<=[a-zA-Z0-9])`(?=[a-zA-Z0-9])", "", deobf)
    if deobf != clean:
        enriched = f"{clean} [DECODED_CLI: {deobf}]"
    else:
        enriched = clean

    found = extract_iocs(deobf)
    has_residual_obf = ("^" in deobf) or ("`" in deobf) or bool(_B64_CMD_RE.search(deobf))
    s2_err = has_residual_obf or (len(found) == 0)
    return enriched, found, s2_err


def _try_decode_b64(token: str) -> str:
    pad = "=" * ((4 - len(token) % 4) % 4)
    try:
        raw = base64.b64decode(token + pad, validate=False)
    except Exception:
        return ""
    for enc in ("utf-16-le", "utf-8"):
        try:
            decoded = raw.decode(enc, errors="ignore").strip("\x00\r\n\t ")
            if decoded and sum(c.isprintable() for c in decoded) / len(decoded) > 0.75:
                return decoded
        except Exception:
            continue
    return ""


def normalize_stage2_oracle(raw_text: str):
    """
    Oracle Stage 2 counterfactual: performs full defanging, strips all caret/backtick
    obfuscation, and decodes Base64 PowerShell/CLI payloads into readable text.
    """
    clean = (
        raw_text.replace("[.]", ".")
        .replace("hxxp://", "http://")
        .replace("hxxps://", "https://")
        .replace("[:]", ":")
        .replace("[@]", "@")
    )
    deobf = clean.replace("^", "").replace("`", "")
    decoded_parts = []
    for m in _B64_CMD_RE.finditer(deobf):
        dec = _try_decode_b64(m.group(1))
        if dec:
            decoded_parts.append(dec)

    enriched = deobf
    if decoded_parts:
        enriched = f"{deobf} [DECODED_B64: {' '.join(decoded_parts)}]"
    found = extract_iocs(enriched)
    return enriched, found


# -----------------------------------------------------------------------------
# 2. Attack Graph Construction & Graph Metrics
# -----------------------------------------------------------------------------
TACTIC_ORDER = [
    "reconnaissance",
    "resource-development",
    "initial-access",
    "execution",
    "persistence",
    "privilege-escalation",
    "defense-evasion",
    "credential-access",
    "discovery",
    "lateral-movement",
    "collection",
    "command-and-control",
    "exfiltration",
    "impact",
]


def build_attack_graph(items, tactics_of, incident_id="INC-000"):
    G = nx.DiGraph()
    G.graph["incident_id"] = incident_id
    parsed_items = []
    for it in sorted(items, key=lambda x: str(x.get("timestamp", ""))):
        ts = it.get("timestamp")
        aid = it.get("pred_attack_id")
        host = it.get("host") or "HOST-001"
        iocs = it.get("iocs") or {}

        G.add_node(host, kind="host")
        if aid:
            G.add_node(aid, kind="technique")
            G.add_edge(host, aid, relation="observed", timestamp=ts)
            for t in tactics_of.get(aid, []):
                G.add_node(t, kind="tactic")
                G.add_edge(aid, t, relation="belongs_to", timestamp=ts)
        for ioc_type, vals in iocs.items():
            for v in vals:
                if ioc_type == "process":
                    G.add_node(v, kind="process")
                    G.add_edge(v, host, relation="executed_on", timestamp=ts)
                    if aid:
                        G.add_edge(v, aid, relation="maps_to", timestamp=ts)
                elif ioc_type in ("ipv4", "domain"):
                    G.add_node(v, kind="network")
                    G.add_edge(host, v, relation="connects_to", timestamp=ts)
        if aid:
            all_ioc_vals = {
                v for vals in iocs.values() for v in vals if v and len(str(v)) > 2
            }
            t_ranks = [
                TACTIC_ORDER.index(t) if t in TACTIC_ORDER else 99
                for t in (tactics_of.get(aid) or ["zzz"])
            ]
            min_rank = min(t_ranks) if t_ranks else 99
            parsed_items.append(
                {
                    "aid": aid,
                    "ts": str(ts),
                    "host": host,
                    "iocs": all_ioc_vals,
                    "tactic_rank": min_rank,
                }
            )

    for i, a in enumerate(parsed_items):
        for b in parsed_items[i + 1 :]:
            if (
                a["aid"] == b["aid"]
                or a["ts"] > b["ts"]
                or a["tactic_rank"] > b["tactic_rank"]
            ):
                continue
            shared_iocs = a["iocs"] & b["iocs"]
            same_host = (
                a["host"] != "unknown-host"
                and b["host"] != "unknown-host"
                and a["host"] == b["host"]
            )
            if same_host or len(shared_iocs) > 0:
                link_desc = "same_host" if same_host else "shared_ioc"
                G.add_edge(
                    a["aid"],
                    b["aid"],
                    relation="prerequisite_for",
                    causal_link=link_desc,
                    timestamp=b["ts"],
                )
    return G


def graph_metrics(G, gold_chain):
    tech = {n for n, d in G.nodes(data=True) if d.get("kind") == "technique"}
    gold = set(gold_chain)

    tp_tech = len(tech & gold)
    p_tech = tp_tech / len(tech) if tech else 0.0
    r_tech = tp_tech / len(gold) if gold else 0.0
    f1_tech = (
        (2 * p_tech * r_tech / (p_tech + r_tech)) if (p_tech + r_tech) > 0 else 0.0
    )

    if len(gold_chain) < 2:
        edge_p = np.nan
        edge_r = np.nan
        edge_f1 = np.nan
    else:
        gold_edges = set(zip(gold_chain, gold_chain[1:]))
        pred_edges = {
            (u, v)
            for u, v, d in G.edges(data=True)
            if d.get("relation") == "prerequisite_for"
        }
        tp_edge = len(pred_edges & gold_edges)
        edge_p = tp_edge / len(pred_edges) if pred_edges else 0.0
        edge_r = tp_edge / len(gold_edges) if gold_edges else 0.0
        edge_f1 = (
            (2 * edge_p * edge_r / (edge_p + edge_r))
            if (edge_p + edge_r) > 0
            else 0.0
        )

    return {
        "tech_f1": round(f1_tech, 4),
        "edge_p": round(edge_p, 4) if not np.isnan(edge_p) else np.nan,
        "edge_r": round(edge_r, 4) if not np.isnan(edge_r) else np.nan,
        "edge_f1": round(edge_f1, 4) if not np.isnan(edge_f1) else np.nan,
    }


# -----------------------------------------------------------------------------
# 3. Campaign-Clustered Bootstrap Statistics
# -----------------------------------------------------------------------------
def compute_summary_stats(df: pd.DataFrame) -> dict:
    """Compute all error-propagation metrics on a DataFrame of windows."""
    d_s2_s3 = (df["s3_tech_f1_oracle_s2"] - df["s3_tech_f1_observed"]).mean()
    d_s2_s9 = (df["s9_mit_ndcg3_oracle_s2"] - df["s9_mit_ndcg3_observed"]).mean()

    has_s2_err = df["s2_ioc_cli_error"] == 1
    has_s3_err = df["s3_tech_f1_observed"] < 0.80

    n_s2_err = int(has_s2_err.sum())
    n_s2_clean = int((~has_s2_err).sum())

    p_s3_given_s2_err = (
        float((has_s3_err & has_s2_err).sum() / n_s2_err) if n_s2_err > 0 else np.nan
    )
    p_s3_given_s2_clean = (
        float((has_s3_err & ~has_s2_err).sum() / n_s2_clean)
        if n_s2_clean > 0
        else np.nan
    )
    if (
        not np.isnan(p_s3_given_s2_err)
        and not np.isnan(p_s3_given_s2_clean)
        and p_s3_given_s2_clean > 0
    ):
        risk_ratio = p_s3_given_s2_err / p_s3_given_s2_clean
    else:
        risk_ratio = np.nan

    # Stage 3 -> Stage 7 Elasticity (multi-tech windows where gold edges exist)
    df_multi = df.dropna(subset=["s7_edge_f1_observed", "s7_edge_f1_oracle_s3"])
    if len(df_multi) > 0:
        m_tech_multi = float(df_multi["s3_tech_f1_observed"].mean())
        m_edge_obs = float(df_multi["s7_edge_f1_observed"].mean())
        m_edge_orc = float(df_multi["s7_edge_f1_oracle_s3"].mean())
        r_3_7 = m_edge_obs / max(1e-6, m_edge_orc) if m_edge_orc > 0 else 0.0
        eta_3_7 = (1.0 - r_3_7) / max(1e-6, 1.0 - m_tech_multi)
    else:
        eta_3_7 = np.nan

    # Stage 3 -> Stage 9 Elasticity (windows with valid STIX mitigations)
    df_mit = df.dropna(subset=["s9_mit_ndcg3_observed", "s9_mit_ndcg3_oracle_s3"])
    if len(df_mit) > 0:
        m_tech_mit = float(df_mit["s3_tech_f1_observed"].mean())
        m_mit_obs = float(df_mit["s9_mit_ndcg3_observed"].mean())
        m_mit_orc = float(df_mit["s9_mit_ndcg3_oracle_s3"].mean())
        r_3_9 = m_mit_obs / max(1e-6, m_mit_orc) if m_mit_orc > 0 else 0.0
        eta_3_9 = (1.0 - r_3_9) / max(1e-6, 1.0 - m_tech_mit)
    else:
        eta_3_9 = np.nan

    return {
        "Delta_Oracle_S2_to_S3_TechF1": float(d_s2_s3),
        "Delta_Oracle_S2_to_S9_MitNDCG3": float(d_s2_s9),
        "P(S3_error|S2_error)": p_s3_given_s2_err,
        "P(S3_error|S2_clean)": p_s3_given_s2_clean,
        "Risk_Ratio_S2_to_S3": float(risk_ratio) if not np.isnan(risk_ratio) else np.nan,
        "Stage_Elasticity_3_to_7 (Graph)": float(eta_3_7) if not np.isnan(eta_3_7) else np.nan,
        "Stage_Elasticity_3_to_9 (Mitigation)": float(eta_3_9) if not np.isnan(eta_3_9) else np.nan,
    }


def cluster_bootstrap_summary(df: pd.DataFrame, B: int = 2000, seed: int = 42):
    point = compute_summary_stats(df)
    camps = df["campaign_id"].unique()
    rng = np.random.RandomState(seed)
    grp_dfs = {c: df[df["campaign_id"] == c] for c in camps}

    boot_vals = defaultdict(list)
    for _ in range(B):
        samp = rng.choice(camps, size=len(camps), replace=True)
        b_df = pd.concat([grp_dfs[c] for c in samp], ignore_index=True)
        stats = compute_summary_stats(b_df)
        for k, v in stats.items():
            if not np.isnan(v):
                boot_vals[k].append(v)

    results = {}
    for k, val in point.items():
        arr = boot_vals.get(k, [])
        if len(arr) >= 20:
            lo, hi = np.percentile(arr, [2.5, 97.5])
        else:
            lo, hi = val, val
        results[k] = (val, float(lo), float(hi))
    return results


# -----------------------------------------------------------------------------
# 4. Main Execution
# -----------------------------------------------------------------------------
def main():
    print("[1/4] Loading ATT&CK KB, MITRE STIX Mitigation Engine, and fitting Fold-0 HierarchicalMapper...")
    df_techniques, _, _, _ = load_attack()
    bench_df = get_canonical_benchmark()
    tr, _, _ = group_split(bench_df, seed=7)

    mapper = HierarchicalMapper(df_techniques, tr, alpha=0.65, C=8.0, auto_tune_alpha=True)
    mit_engine = get_mitigation_engine()
    print(f"  [+] HierarchicalMapper fitted on Fold-0 train_b (alpha*={mapper.best_alpha:.2f})")
    print(f"  [+] STIX Mitigation Engine loaded ({len(mit_engine.valid_mitigations)} valid M1xxx IDs)")

    tactics_of = defaultdict(list)
    for _, r in df_techniques.iterrows():
        aid = str(r["attack_id"]).strip().upper()
        tac = str(r.get("tactic", "")).strip().lower()
        if tac:
            tactics_of[aid].append(tac)

    print("[2/4] Loading locked real-telemetry corpus (120 eval Tier-A + 400 Tier-B)...")
    df_inc = pd.read_csv(CORPUS_DIR / "incidents.csv")
    df_target = df_inc[
        ((df_inc["tier"] == "Tier-A") & (df_inc["split"] == "eval"))
        | (df_inc["tier"] == "Tier-B")
    ].copy()

    n_a = int((df_target["tier"] == "Tier-A").sum())
    n_b = int((df_target["tier"] == "Tier-B").sum())
    n_camps = int(df_target["campaign_id"].nunique())
    print(f"  [+] Target windows: Tier-A eval={n_a}, Tier-B={n_b}, Total={len(df_target)}, Campaigns={n_camps}")
    if n_a != 120 or n_b != 400:
        raise ValueError(f"Expected 120 eval Tier-A + 400 Tier-B windows, got Tier-A={n_a}, Tier-B={n_b}")

    target_wids = set(df_target["window_id"])
    events_by_win = defaultdict(list)
    with gzip.open(CORPUS_DIR / "events.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev["window_id"] in target_wids:
                events_by_win[ev["window_id"]].append(ev)

    print("[3/4] Running CPU error-propagation pipeline across 520 real windows...")
    records = []
    for _, row in df_target.iterrows():
        wid = row["window_id"]
        tier = row["tier"]
        corpus = row["corpus"]
        cid = row["campaign_id"]
        host = row["host"]
        gold_chain = json.loads(row["techniques"])
        evs = sorted(events_by_win.get(wid, []), key=lambda x: x.get("event_idx", 0))[:12]
        if not evs:
            continue

        items_obs = []
        items_orc_s2 = []
        items_orc_s3 = []

        s2_errors = 0
        s2_error_caused_s3_miss = 0
        total_iocs = 0

        for ev in evs:
            raw_text = str(ev["raw_text"])
            ts = ev.get("timestamp", "")

            norm_obs, iocs_obs, ev_s2_err = normalize_stage2_observed(raw_text)
            norm_orc, iocs_orc = normalize_stage2_oracle(raw_text)
            if ev_s2_err:
                s2_errors += 1
            total_iocs += sum(len(v) for v in iocs_obs.values())

            preds_obs = mapper.ranked(norm_obs, top_k=2)
            pred_aid_obs = preds_obs[0]["attack_id"] if preds_obs else None
            s1 = preds_obs[0]["score"] if preds_obs else 0.0
            s2 = preds_obs[1]["score"] if len(preds_obs) > 1 else 0.0
            margin_obs = s1 - s2

            preds_orc = mapper.ranked(norm_orc, top_k=2)
            pred_aid_orc = preds_orc[0]["attack_id"] if preds_orc else None

            if ev_s2_err and (pred_aid_obs not in gold_chain) and (pred_aid_orc in gold_chain):
                s2_error_caused_s3_miss += 1

            items_obs.append(
                {
                    "pred_attack_id": pred_aid_obs,
                    "margin": margin_obs,
                    "host": host,
                    "timestamp": ts,
                    "iocs": iocs_obs,
                }
            )
            items_orc_s2.append(
                {
                    "pred_attack_id": pred_aid_orc,
                    "margin": 1.0,
                    "host": host,
                    "timestamp": ts,
                    "iocs": iocs_orc,
                }
            )

        for g_aid in gold_chain:
            items_orc_s3.append(
                {
                    "pred_attack_id": g_aid,
                    "margin": 1.0,
                    "host": host,
                    "timestamp": evs[0].get("timestamp", ""),
                    "iocs": items_obs[0]["iocs"] if items_obs else {},
                }
            )

        G_obs = build_attack_graph(items_obs, tactics_of, incident_id=wid)
        G_orc_s2 = build_attack_graph(items_orc_s2, tactics_of, incident_id=wid)
        G_orc_s3 = build_attack_graph(items_orc_s3, tactics_of, incident_id=wid)

        m_obs = graph_metrics(G_obs, gold_chain)
        m_orc_s2 = graph_metrics(G_orc_s2, gold_chain)
        m_orc_s3 = graph_metrics(G_orc_s3, gold_chain)

        pred_techs_obs = [it["pred_attack_id"] for it in items_obs if it["pred_attack_id"]]
        pred_techs_orc_s2 = [it["pred_attack_id"] for it in items_orc_s2 if it["pred_attack_id"]]

        ndcg_obs = mit_engine.compute_mitigation_ndcg(pred_techs_obs, gold_chain, k=3)
        ndcg_orc_s2 = mit_engine.compute_mitigation_ndcg(pred_techs_orc_s2, gold_chain, k=3)
        ndcg_orc_s3 = mit_engine.compute_mitigation_ndcg(gold_chain, gold_chain, k=3)

        win_s2_err = int((total_iocs == 0) or (s2_errors == len(evs)))
        records.append(
            {
                "window_id": wid,
                "tier": tier,
                "corpus": corpus,
                "campaign_id": cid,
                "n_events": len(evs),
                "n_gold_techs": len(gold_chain),
                "s2_ioc_cli_error": win_s2_err,
                "s2_error_caused_s3_miss": s2_error_caused_s3_miss,
                "s3_tech_f1_observed": m_obs["tech_f1"],
                "s3_tech_f1_oracle_s2": m_orc_s2["tech_f1"],
                "s3_tech_f1_oracle_s3": 1.0,
                "s7_edge_f1_observed": m_obs["edge_f1"],
                "s7_edge_f1_oracle_s2": m_orc_s2["edge_f1"],
                "s7_edge_f1_oracle_s3": m_orc_s3["edge_f1"],
                "s9_mit_ndcg3_observed": round(ndcg_obs, 4) if ndcg_obs is not None else np.nan,
                "s9_mit_ndcg3_oracle_s2": round(ndcg_orc_s2, 4) if ndcg_orc_s2 is not None else np.nan,
                "s9_mit_ndcg3_oracle_s3": round(ndcg_orc_s3, 4) if ndcg_orc_s3 is not None else np.nan,
                "mean_s3_margin": round(float(np.mean([it["margin"] for it in items_obs])), 4),
            }
        )

    df_win = pd.DataFrame(records)
    per_win_path = OUT / "real_error_propagation_per_window.csv"
    df_win.to_csv(per_win_path, index=False)
    print(f"  [+] Saved {len(df_win)} per-window evaluations to {per_win_path}")

    print("[4/4] Computing campaign-clustered bootstrap 95% CIs (B=2,000) across all metrics...")
    interpretations = {
        "Delta_Oracle_S2_to_S3_TechF1": "Causal recovery in Stage 3 Tech F1 under Oracle S2 decoding",
        "Delta_Oracle_S2_to_S9_MitNDCG3": "Downstream M1xxx mitigation recovery under Oracle S2 decoding",
        "P(S3_error|S2_error)": "Conditional Stage 3 failure rate under Stage 2 IOC/CLI error",
        "P(S3_error|S2_clean)": "Baseline Stage 3 failure rate under clean Stage 2 extraction",
        "Risk_Ratio_S2_to_S3": "Relative risk of Stage 3 failure given Stage 2 extraction error",
        "Stage_Elasticity_3_to_7 (Graph)": "Stage 3->7 graph edge elasticity (eta > 1 amplification, <= 1 buffering)",
        "Stage_Elasticity_3_to_9 (Mitigation)": "Stage 3->9 mitigation elasticity (eta > 1 amplification, <= 1 buffering)",
    }

    t4_rows = []
    slices = [
        ("Combined (Tier-A Eval + Tier-B)", df_win),
        ("Tier-A Eval (Multi-Tech)", df_win[df_win["tier"] == "Tier-A"]),
        ("Tier-B (Single-Tech)", df_win[df_win["tier"] == "Tier-B"]),
    ]

    for slice_name, sub_df in slices:
        if sub_df.empty:
            continue
        boot_res = cluster_bootstrap_summary(sub_df, B=2000, seed=42)
        n_w = len(sub_df)
        n_c = int(sub_df["campaign_id"].nunique())
        for metric_name, (val, lo, hi) in boot_res.items():
            if np.isnan(val):
                continue
            t4_rows.append(
                {
                    "slice": slice_name,
                    "n_windows": n_w,
                    "n_campaigns": n_c,
                    "metric": metric_name,
                    "value": round(val, 4),
                    "ci95_low": round(lo, 4),
                    "ci95_high": round(hi, 4),
                    "interpretation": interpretations[metric_name],
                }
            )

    df_t4 = pd.DataFrame(t4_rows)
    t4_path = OUT / "real_error_propagation_t4.csv"
    df_t4.to_csv(t4_path, index=False)
    print(f"  [+] Saved Table T4 to {t4_path}")
    print("=" * 90)
    print(df_t4.to_string(index=False))
    print("=" * 90)


if __name__ == "__main__":
    main()
