"""
ctab.risk
=========
Stage 8 Learned Calibration and Risk Scoring.
"""

import numpy as np
from scipy.optimize import lsq_linear

BASE_WEIGHTS_V5 = {
    "cvss": 0.40,
    "actor": 0.25,
    "stage": 0.20,
    "graph": 0.15,
    "conf": 0.00,
}

def normalize_cvss(val):
    if val is None:
        return 0.0
    try:
        return float(np.clip(float(val) / 10.0, 0.0, 1.0))
    except Exception:
        return 0.0

def compute_risk_score(components, weights=None):
    weights = weights or BASE_WEIGHTS_V5
    available = {}
    for k, w in weights.items():
        v = components.get(k)
        if v is None:
            continue
        try:
            available[k] = (w, float(np.clip(v, 0.0, 1.0)))
        except Exception:
            continue

    if not available:
        return {
            "risk_score": 0.0,
            "risk_level": "Low",
            "components_used": [],
            "weight_coverage": 0.0,
        }

    total_w = sum(w for w, _ in available.values())
    raw = sum(w * v for w, v in available.values()) / total_w if total_w > 0 else 0.0
    score = round(raw * 100.0, 2)
    level = "Low" if score < 25 else "Medium" if score < 50 else "High" if score < 75 else "Critical"

    return {
        "risk_score": score,
        "risk_level": level,
        "components_used": sorted(available.keys()),
        "weight_coverage": round(total_w / max(1e-6, sum(weights.values())), 4),
    }

def fit_chain_risk_weights(X, y, bounds=(0.05, 0.45)):
    """
    Fits non-negative bounded component weights strictly on training folds.
    """
    X_arr = np.nan_to_num(np.array(X, dtype=np.float64), nan=0.0)
    y_arr = np.nan_to_num(np.array(y, dtype=np.float64), nan=0.0)
    res = lsq_linear(X_arr, y_arr, bounds=bounds)
    total = res.x.sum()
    w_norm = res.x / total if total > 0 else np.array([0.20] * len(res.x))
    keys = ["cvss", "actor", "stage", "graph", "conf"][:len(w_norm)]
    return {k: round(float(v), 4) for k, v in zip(keys, w_norm)}


FORBIDDEN_WINDOW_SIZE_KEYS = frozenset({
    "n_events", "event_count", "num_events",
    "node_count", "n_nodes", "raw_node_count", "num_nodes",
    "edge_count", "n_edges", "raw_edge_count", "num_edges",
})


def assert_no_window_size_confounds(signals: dict):
    """Strictly forbid n_events, raw node count, or raw edge count in Stage-8 escalation gating."""
    present = FORBIDDEN_WINDOW_SIZE_KEYS.intersection(signals.keys())
    if present:
        raise ValueError(
            f"Forbidden window-size confound feature(s) in Stage-8 gating: {sorted(present)}"
        )


def extract_invariant_stage8_features(window_signals: dict) -> dict:
    """
    Extract window-size-invariant Stage-8 gating features ONLY:
      - max_top1_conf: max Stage-3 top-1 confidence across window events [0, 1]
      - mean_top2_margin: mean Stage-3 (top1 - top2) score margin [0, 1]
      - tactic_diversity_ge2: 1.0 if |unique_tactics| >= 2 else 0.0
      - high_conf_ioc_cve: high-confidence IOC / CVE indicator in [0, 1]
    Strictly forbids n_events, raw node count, or raw edge count.
    """
    assert_no_window_size_confounds(window_signals)

    max_top1_conf = float(np.clip(window_signals.get("max_top1_conf", 0.0), 0.0, 1.0))
    mean_top2_margin = float(np.clip(window_signals.get("mean_top2_margin", 0.0), 0.0, 1.0))
    unique_tactics = window_signals.get("unique_tactics")
    if unique_tactics is not None:
        n_tactics = len(set(unique_tactics))
    else:
        n_tactics = int(window_signals.get("unique_tactic_count", 0))
    tactic_diversity_ge2 = 1.0 if n_tactics >= 2 else 0.0

    raw_ioc_cve = window_signals.get("high_conf_ioc_cve", 0.0)
    high_conf_ioc_cve = float(np.clip(float(raw_ioc_cve), 0.0, 1.0))

    return {
        "max_top1_conf": round(max_top1_conf, 6),
        "mean_top2_margin": round(mean_top2_margin, 6),
        "unique_tactic_count": n_tactics,
        "tactic_diversity_ge2": tactic_diversity_ge2,
        "high_conf_ioc_cve": round(high_conf_ioc_cve, 6),
    }


def compute_invariant_stage8_score(features: dict) -> float:
    """
    Window-size-invariant Stage-8 escalation score in [0, 1].
    Depends exclusively on max/top-2 confidence, distinct ATT&CK tactic diversity (|unique_tactics|>=2),
    high-confidence IOC/CVE indicators, and mean top-2 margin.
    """
    f = extract_invariant_stage8_features(features)
    score = (
        0.40 * f["max_top1_conf"]
        + 0.25 * f["tactic_diversity_ge2"]
        + 0.20 * f["high_conf_ioc_cve"]
        + 0.15 * f["mean_top2_margin"]
    )
    return round(float(np.clip(score, 0.0, 1.0)), 6)


def gate_stage8_escalation(window_signals: dict, theta_8: float = 0.45) -> dict:
    """
    Stage-8 escalation gate using strictly window-size-invariant features.
    """
    feats = extract_invariant_stage8_features(window_signals)
    score = compute_invariant_stage8_score(feats)
    return {
        "escalate": bool(score >= float(theta_8)),
        "stage8_score": score,
        "theta_8": float(theta_8),
        "features": feats,
    }


def fit_stage3_stage8_thresholds(
    calib_records: list,
    target_benign_fer: float = 0.05,
    min_malicious_recall: float = 0.75,
) -> dict:
    """
    Fit Stage-3 (theta_3) and Stage-8 (theta_8) thresholds EXCLUSIVELY on calib records
    using window-size-invariant features only.
    Selects (theta_3*, theta_8*) on calib to minimize Benign FER subject to
    Malicious_Recall_calib >= min_malicious_recall (default 0.75), preventing
    degenerate abstention.
    Each record must have:
      - 'is_malicious': bool (True for Tier-A/B, False for Tier-C)
      - 'max_top1_conf', 'mean_top2_margin', 'unique_tactics' (or 'unique_tactic_count'), 'high_conf_ioc_cve'
      - optional 'split': if present, must equal 'calib'
    """
    if not calib_records:
        raise ValueError("calib_records cannot be empty when fitting (theta_3, theta_8).")

    for rec in calib_records:
        if "split" in rec and rec["split"] != "calib":
            raise ValueError(f"Leakage guard: non-calib record ({rec['split']}) passed to fit_stage3_stage8_thresholds!")
        assert_no_window_size_confounds(rec)

    mal_recs = [r for r in calib_records if r.get("is_malicious")]
    ben_recs = [r for r in calib_records if not r.get("is_malicious")]

    best = None
    for t3 in np.round(np.linspace(0.05, 0.25, 9), 4):
        for t8 in np.round(np.linspace(0.15, 0.75, 25), 4):
            ben_fp = 0
            for r in ben_recs:
                s8 = compute_invariant_stage8_score(r)
                # Escalate if Stage-8 invariant score >= theta_8 OR Stage-3 margin < theta_3 with high conf
                esc = (s8 >= t8) or (float(r.get("max_top1_conf", 0.0)) >= 0.55 and float(r.get("mean_top2_margin", 1.0)) < t3)
                if esc:
                    ben_fp += 1
            fer = ben_fp / max(1, len(ben_recs))

            mal_tp = 0
            for r in mal_recs:
                s8 = compute_invariant_stage8_score(r)
                esc = (s8 >= t8) or (float(r.get("max_top1_conf", 0.0)) >= 0.55 and float(r.get("mean_top2_margin", 1.0)) < t3)
                if esc:
                    mal_tp += 1
            rec_rate = mal_tp / max(1, len(mal_recs))

            feasible = rec_rate >= min_malicious_recall
            # Among feasible (Malicious_Recall_calib >= 0.75), minimize Benign FER, then maximize recall
            key = (1 if feasible else 0, -fer if feasible else rec_rate, rec_rate, -fer, float(t8))
            if best is None or key > best[0]:
                best = (key, {
                    "theta_3": float(t3),
                    "theta_8": float(t8),
                    "calib_malicious_recall": round(rec_rate, 4),
                    "calib_benign_fer": round(fer, 4),
                    "min_malicious_recall": float(min_malicious_recall),
                    "n_calib_malicious": len(mal_recs),
                    "n_calib_benign": len(ben_recs),
                })

    return best[1]


def compute_longest_quartile_benign_fer(eval_benign_records: list, min_n_events: int = 8) -> dict:
    """
    Compute stratified Benign FER on the longest quartile of benign windows (n_events >= 8,
    plus empirical >= q75 fallback if max n_events < 8).
    Each record should have 'n_events' (used ONLY for post-hoc stratification logging, never gating)
    and 'escalated' (bool).
    """
    def _wilson(fp_cnt, total_cnt):
        if total_cnt <= 0:
            return 0.0, [0.0, 0.0]
        p = fp_cnt / total_cnt
        z = 1.95996
        denom = 1.0 + (z**2 / total_cnt)
        centre = (p + (z**2 / (2 * total_cnt))) / denom
        margin = (z / denom) * np.sqrt((p * (1.0 - p) / total_cnt) + (z**2 / (4 * total_cnt**2)))
        return round(float(p), 4), [round(float(max(0.0, centre - margin)), 4), round(float(min(1.0, centre + margin)), 4)]

    long_ge8 = [r for r in eval_benign_records if int(r.get("n_events", 0)) >= min_n_events]
    fer_ge8, ci_ge8 = _wilson(sum(1 for r in long_ge8 if r.get("escalated")), len(long_ge8))

    counts = [int(r.get("n_events", 0)) for r in eval_benign_records]
    q75 = float(np.percentile(counts, 75)) if counts else float(min_n_events)
    long_q75 = [r for r in eval_benign_records if int(r.get("n_events", 0)) >= q75]
    fer_q75, ci_q75 = _wilson(sum(1 for r in long_q75 if r.get("escalated")), len(long_q75))

    return {
        "n_longest_quartile_benign_ge8": len(long_ge8),
        "min_n_events": min_n_events,
        "benign_fer_ge8": fer_ge8,
        "benign_fer_ge8_ci95": ci_ge8,
        "q75_n_events": q75,
        "n_longest_quartile_q75": len(long_q75),
        "benign_fp_q75": sum(1 for r in long_q75 if r.get("escalated")),
        "benign_fer_q75": fer_q75,
        "benign_fer_q75_ci95": ci_q75,
    }
