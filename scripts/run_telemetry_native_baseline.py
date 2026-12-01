#!/usr/bin/env python3
"""Telemetry-native baseline for RQ1 (Part 4 of the pre-submission package).

Question: is the mappers' collapse on runtime telemetry a property of the
input distribution, or only of mappers fitted to rule prose? A model fitted
to the telemetry itself is the control.

Design (all local, no API calls):
- Features: TF-IDF (word unigrams+bigrams, min_df=2, sublinear) over the
  concatenated raw_text of each window's events (events.jsonl.gz).
- Model: multinomial logistic regression (sklearn, lbfgs, C=1.0,
  class_weight='balanced'), single-label.
- Training pool: the 73 calibration (calib) Tier-B windows -- the only
  single-label technique windows in the calibration split, matching the
  Tier-B Top-1 task the five mappers are scored on in Table T3.
- Validation: leave-one-campaign-out (LOCO) over the 30 calib campaigns
  that contain Tier-B windows; report pooled LOCO Top-1.
- Test: train on all 73 calib Tier-B windows, predict Top-1 on the
  held-out eval Tier-B windows, per corpus (OTRF N=65, Splunk N=262).
  Metric: Top-1 Exact against the window's single gold technique (the
  Tier-B Top1_AnyTag of Table T3 reduces to this). 95% CIs:
  campaign-clustered percentile bootstrap (B=2000, seed 42), the same
  estimator as Table T3's telemetry rows.
- Label coverage: the campaign-disjoint split puts whole techniques in
  eval only. We report the share of eval windows whose gold technique
  appears anywhere in the calib gold sets, and Top-1 restricted to those
  covered windows, so unseen-label failure is separated from confusion.

Note on comparability: the five mappers are not fitted on calib, so
Table T3 scores them on all 400 Tier-B windows; the native baseline is
scored on the 327 eval windows only (the stricter, truly held-out
protocol). The baseline also sees each window's full event text, where
the Table T3 mapper protocol truncates to the first 12 events. Both
differences favour the baseline, not the mappers.

Output: artifacts/telemetry_native_baseline.csv
"""
import ast
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT = ART / "telemetry_native_baseline.csv"
SEED = 42
B = 2000


def load_window_texts():
    texts = defaultdict(list)
    with gzip.open(ART / "corpus" / "events.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            ev = json.loads(line)
            texts[ev["window_id"]].append(ev.get("raw_text") or "")
    return {wid: "\n".join(parts) for wid, parts in texts.items()}


def cluster_bootstrap_ci(df, y_true, y_pred, rng):
    """Campaign-clustered percentile bootstrap of accuracy, as in T3."""
    campaigns = df["campaign_id"].unique()
    by_camp = {c: np.where(df["campaign_id"].values == c)[0] for c in campaigns}
    correct = (np.asarray(y_true) == np.asarray(y_pred)).astype(float)
    stats = []
    for _ in range(B):
        sampled = rng.choice(campaigns, size=len(campaigns), replace=True)
        idx = np.concatenate([by_camp[c] for c in sampled])
        stats.append(correct[idx].mean())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main():
    inc = pd.read_csv(ART / "corpus" / "incidents.csv")
    inc["techs"] = inc["techniques"].apply(ast.literal_eval)
    texts = load_window_texts()
    inc["text"] = inc["window_id"].map(texts).fillna("")

    calib_b = inc[(inc.split == "calib") & (inc.tier == "Tier-B")].copy()
    calib_b["gold"] = calib_b["techs"].apply(lambda t: t[0])
    eval_b = inc[(inc.split == "eval") & (inc.tier == "Tier-B")].copy()
    eval_b["gold"] = eval_b["techs"].apply(lambda t: t[0])

    def make_xy(frame):
        vec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                              sublinear_tf=True, max_features=20000,
                              token_pattern=r"[a-z0-9_./\\\-]{2,}")
        X = vec.fit_transform(frame["text"])
        return vec, X

    def fit_predict(train, test):
        vec, Xtr = make_xy(train)
        Xte = vec.transform(test["text"])
        clf = LogisticRegression(C=1.0, class_weight="balanced",
                                 max_iter=2000, solver="lbfgs")
        clf.fit(Xtr, train["gold"])
        return clf.predict(Xte)

    rows = []

    # ---- LOCO validation on calib Tier-B --------------------------------
    loco_true, loco_pred = [], []
    for camp in sorted(calib_b["campaign_id"].unique()):
        tr = calib_b[calib_b.campaign_id != camp]
        te = calib_b[calib_b.campaign_id == camp]
        if te.empty or tr["gold"].nunique() < 2:
            continue
        pred = fit_predict(tr, te)
        loco_true.extend(te["gold"])
        loco_pred.extend(pred)
    loco_acc = float(np.mean(np.array(loco_true) == np.array(loco_pred)))
    rows.append({"domain": "Calib Tier-B (LOCO validation)", "n": len(loco_true),
                 "top1_exact": round(loco_acc, 4), "ci95_low": "", "ci95_high": "",
                 "label_coverage": "", "top1_on_covered": "", "n_covered": ""})
    print(f"LOCO calib Tier-B: n={len(loco_true)} Top-1={loco_acc:.4f}")

    # ---- Train on all calib Tier-B, test on eval Tier-B ------------------
    calib_gold_sets = set(t for ts in inc[inc.split == "calib"]["techs"] for t in ts)
    rng = np.random.default_rng(SEED)
    pooled_true, pooled_pred = [], []
    for corpus, dom in [("OTRF-Security-Datasets", "OTRF Tier-B (Single-Tech)"),
                        ("Splunk-Attack-Data", "Splunk Tier-B (Single-Tech)")]:
        te = eval_b[eval_b.corpus == corpus].copy()
        pred = fit_predict(calib_b, te)
        te["pred"] = pred
        acc = float((te["pred"] == te["gold"]).mean())
        lo, hi = cluster_bootstrap_ci(te, te["gold"].values, te["pred"].values, rng)
        covered = te[te["gold"].isin(calib_gold_sets)]
        cov_share = len(covered) / len(te)
        acc_cov = float((covered["pred"] == covered["gold"]).mean()) if len(covered) else float("nan")
        rows.append({"domain": dom, "n": len(te), "top1_exact": round(acc, 4),
                     "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                     "label_coverage": round(cov_share, 4),
                     "top1_on_covered": round(acc_cov, 4), "n_covered": len(covered)})
        pooled_true.extend(te["gold"]); pooled_pred.extend(te["pred"])
        print(f"{dom}: n={len(te)} Top-1={acc:.4f} [{lo:.4f},{hi:.4f}] "
              f"coverage={cov_share:.3f} Top-1|covered={acc_cov:.4f} (n={len(covered)})")

    pooled = float(np.mean(np.array(pooled_true) == np.array(pooled_pred)))
    rows.append({"domain": "Pooled Tier-B (eval)", "n": len(pooled_true),
                 "top1_exact": round(pooled, 4), "ci95_low": "", "ci95_high": "",
                 "label_coverage": round(float(np.mean([g in calib_gold_sets for g in pooled_true])), 4),
                 "top1_on_covered": "", "n_covered": ""})
    print(f"Pooled eval Tier-B Top-1={pooled:.4f} (n={len(pooled_true)})")

    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
