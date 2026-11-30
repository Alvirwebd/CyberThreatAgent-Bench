"""
scripts/tighten_corpus_w2.py
===========================
Week 2/3 Corpus Hygiene & Leakage Preflight (0 LLM API Calls — 100% Local CPU):
1. Enforces Probe 2 within-capture (campaign_id, host) attack-to-benign temporal gap >= 120.0s:
   drops any Tier-C window within 120s of a labelled attack window in the same (campaign_id, host),
   and replenishes Tier-A / Tier-C from Splunk attack_data captures if needed.
2. Locks strict campaign-disjoint calib vs. eval split in artifacts/corpus/incidents.csv:
   - 0 shared campaign_id between calib and eval across all tiers
   - >=25 calib Tier-A and exactly 120 eval Tier-A
   - >=25 calib Tier-C and exactly 120 eval Tier-C
3. Updates Table T1 (artifacts/latex/table_t1_corpus_datasheet.tex) & datasheet.json.
4. Computes all 3 Leakage Probes (artifacts/corpus/leakage_probes.json) and asserts:
   - min_within_capture_attack_benign_gap_seconds >= 120.0
   - probe_2_calib_eval_shared_campaigns == 0
   - probe_3_duplicate_sha256_sigma_vs_corpus == 0
"""

import re
import json
import gzip
import hashlib
import sys
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(".").resolve()))
from ctab import load_attack, get_canonical_benchmark, group_split, HierarchicalMapper
from scripts.build_incident_corpus import (
    fetch_and_parse_splunk,
    segment_events_leak_free,
    is_benign_event,
    has_sec_relevant_noise,
    clean_log_text,
)

ROOT = Path(".").resolve()
CORPUS_DIR = ROOT / "artifacts" / "corpus"
LATEX_DIR = ROOT / "artifacts" / "latex"

inc_path = CORPUS_DIR / "incidents.csv"
ev_path = CORPUS_DIR / "events.jsonl.gz"


def interval_gap_seconds(t0_a, t1_a, t0_b, t1_b):
    if t0_b >= t1_a:
        return (t0_b - t1_a).total_seconds()
    if t0_a >= t1_b:
        return (t0_a - t1_b).total_seconds()
    return 0.0


def compute_within_capture_gaps(df_inc):
    mal = df_inc[df_inc["tier"].isin(["Tier-A", "Tier-B"])]
    ben = df_inc[df_inc["tier"] == "Tier-C"]
    shared_ch = set(zip(mal["campaign_id"], mal["host"])) & set(zip(ben["campaign_id"], ben["host"]))
    bad_wids = set()
    min_gap = None
    for camp, host in shared_ch:
        m_sub = mal[(mal["campaign_id"] == camp) & (mal["host"] == host)]
        b_sub = ben[(ben["campaign_id"] == camp) & (ben["host"] == host)]
        for _, mr in m_sub.iterrows():
            mt0 = datetime.fromisoformat(mr["t_start"])
            mt1 = datetime.fromisoformat(mr["t_end"])
            for _, br in b_sub.iterrows():
                bt0 = datetime.fromisoformat(br["t_start"])
                bt1 = datetime.fromisoformat(br["t_end"])
                gap = interval_gap_seconds(mt0, mt1, bt0, bt1)
                if min_gap is None or gap < min_gap:
                    min_gap = gap
                if gap < 120.0:
                    bad_wids.add(br["window_id"])
    return shared_ch, min_gap, bad_wids


def replenish_pool(df_inc, events_by_win, sigma_hashes, need_a, need_c):
    if need_a <= 0 and need_c <= 0:
        return df_inc, events_by_win

    print(f"[Replenish] Harvesting additional real candidates (need Tier-A={need_a}, Tier-C={need_c})...")
    escu_map = json.loads((CORPUS_DIR / "escu_detection_metadata.json").read_text(encoding="utf-8"))
    existing_camps = set(df_inc["campaign_id"].unique())

    seen_win_hashes = set()
    for _, r in df_inc.iterrows():
        evs = events_by_win.get(r["window_id"], [])
        wsig = hashlib.sha256(
            (f"{r['tier']}|{r['host']}|" + "|".join(e["raw_text"] for e in evs)).encode("utf-8")
        ).hexdigest()
        seen_win_hashes.add(wsig)

    # Index existing attack intervals by (campaign_id, host)
    atk_intervals = {}
    for _, r in df_inc[df_inc["tier"].isin(["Tier-A", "Tier-B"])].iterrows():
        key = (r["campaign_id"], r["host"])
        atk_intervals.setdefault(key, []).append(
            (datetime.fromisoformat(r["t_start"]), datetime.fromisoformat(r["t_end"]))
        )

    # Prioritize multi-technique captures and remaining single-technique captures
    cands_paths = [
        (p, m) for p, m in escu_map.items()
        if p.lower().endswith((".log", ".json", ".jsonl"))
    ]
    # Prefer campaigns not yet heavily represented; fetch in small batches and stop early
    multi_p = [(p, m) for p, m in cands_paths if len(m["techniques"]) >= 2]
    single_p = [(p, m) for p, m in cands_paths if len(m["techniques"]) == 1]
    selected_tasks = multi_p[260:420] + single_p[550:720] + multi_p[:80]

    new_rows = []
    next_a_idx = max([int(w.split("-")[-1]) for w in df_inc[df_inc["tier"] == "Tier-A"]["window_id"]] + [-1]) + 1
    next_c_idx = max([int(w.split("-")[-1]) for w in df_inc[df_inc["tier"] == "Tier-C"]["window_id"]] + [-1]) + 1
    added_a, added_c = 0, 0

    for b_start in range(0, len(selected_tasks), 20):
        if added_a >= need_a and added_c >= need_c:
            break
        batch = selected_tasks[b_start:b_start + 20]
        ingested = []
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(fetch_and_parse_splunk, p, m) for p, m in batch]
            for f in as_completed(futs):
                res = f.result()
                if res:
                    ingested.append(res)

        for cap in ingested:
            if added_a >= need_a and added_c >= need_c:
                break
            wins = segment_events_leak_free(cap["events"], cap["campaign_id"], gap_minutes=15, max_events=35)
            cap_atk_intervals = []
            cap_ben_cands = []
            for host, user, w_evs in wins:
                t0, t1 = w_evs[0]["timestamp"], w_evs[-1]["timestamp"]
                h_hash = f"HOST-{hashlib.sha256(host.encode()).hexdigest()[:6].upper()}"
                if all(is_benign_event(e) for e in w_evs) and has_sec_relevant_noise(w_evs):
                    for b_off in range(0, len(w_evs), 6):
                        sub_b = w_evs[b_off:b_off + 6]
                        if len(sub_b) >= 2 and has_sec_relevant_noise(sub_b):
                            cap_ben_cands.append((h_hash, sub_b[0]["timestamp"], sub_b[-1]["timestamp"], sub_b))
                else:
                    cap_atk_intervals.append((h_hash, t0, t1))
                    if added_a < need_a and len(cap["techniques"]) >= 2 and len(w_evs) >= 2:
                        dedup_evs = [
                            e for e in w_evs
                            if hashlib.sha256(e["raw_text"].encode("utf-8")).hexdigest() not in sigma_hashes
                        ]
                        if not dedup_evs:
                            continue
                        wsig = hashlib.sha256(
                            (f"Tier-A|{h_hash}|" + "|".join(e["raw_text"] for e in dedup_evs)).encode("utf-8")
                        ).hexdigest()
                        if wsig in seen_win_hashes:
                            continue
                        seen_win_hashes.add(wsig)
                        wid = f"Tier-A-{next_a_idx:04d}"
                        next_a_idx += 1
                        added_a += 1
                        new_rows.append({
                            "window_id": wid,
                            "tier": "Tier-A",
                            "corpus": cap["corpus"],
                            "license": cap["license"],
                            "campaign_id": cap["campaign_id"],
                            "host": h_hash,
                            "os": dedup_evs[0]["os"],
                            "t_start": t0.isoformat(),
                            "t_end": t1.isoformat(),
                            "n_events": len(dedup_evs),
                            "has_sec_relevant_noise": bool(has_sec_relevant_noise(dedup_evs)),
                            "techniques": json.dumps(list(cap["techniques"])),
                            "n_techniques": len(cap["techniques"]),
                            "split": "eval",
                        })
                        events_by_win[wid] = [
                            {
                                "window_id": wid,
                                "event_idx": ei,
                                "tier": "Tier-A",
                                "timestamp": e["timestamp"].isoformat(),
                                "event_id": e["event_id"],
                                "raw_text": e["raw_text"],
                            }
                            for ei, e in enumerate(dedup_evs)
                        ]
                        atk_intervals.setdefault((cap["campaign_id"], h_hash), []).append((t0, t1))

            for h_hash, bt0, bt1, sub_b in cap_ben_cands:
                if added_c >= need_c:
                    break
                all_atks = atk_intervals.get((cap["campaign_id"], h_hash), []) + [
                    (at0, at1) for ah, at0, at1 in cap_atk_intervals if ah == h_hash
                ]
                if any(interval_gap_seconds(at0, at1, bt0, bt1) < 120.0 for at0, at1 in all_atks):
                    continue
                dedup_evs = [
                    e for e in sub_b
                    if hashlib.sha256(e["raw_text"].encode("utf-8")).hexdigest() not in sigma_hashes
                ]
                if not dedup_evs:
                    continue
                wsig = hashlib.sha256(
                    (f"Tier-C|{h_hash}|" + "|".join(e["raw_text"] for e in dedup_evs)).encode("utf-8")
                ).hexdigest()
                if wsig in seen_win_hashes:
                    continue
                seen_win_hashes.add(wsig)
                wid = f"Tier-C-{next_c_idx:04d}"
                next_c_idx += 1
                added_c += 1
                new_rows.append({
                    "window_id": wid,
                    "tier": "Tier-C",
                    "corpus": cap["corpus"],
                    "license": cap["license"],
                    "campaign_id": cap["campaign_id"],
                    "host": h_hash,
                    "os": dedup_evs[0]["os"],
                    "t_start": bt0.isoformat(),
                    "t_end": bt1.isoformat(),
                    "n_events": len(dedup_evs),
                    "has_sec_relevant_noise": bool(has_sec_relevant_noise(dedup_evs)),
                    "techniques": json.dumps([]),
                    "n_techniques": 0,
                    "split": "eval",
                })
                events_by_win[wid] = [
                    {
                        "window_id": wid,
                        "event_idx": ei,
                        "tier": "Tier-C",
                        "timestamp": e["timestamp"].isoformat(),
                        "event_id": e["event_id"],
                        "raw_text": e["raw_text"],
                    }
                    for ei, e in enumerate(dedup_evs)
                ]
        print(f"  [batch {b_start//20 + 1}] added_a={added_a}/{need_a}, added_c={added_c}/{need_c}", flush=True)

    if new_rows:
        df_inc = pd.concat([df_inc, pd.DataFrame(new_rows)], ignore_index=True)
    print(f"  [+] Replenished: +{added_a} Tier-A, +{added_c} Tier-C")
    return df_inc, events_by_win


def assign_exact_campaign_disjoint_split(df_inc, seed=42):
    """
    Assigns campaign-disjoint calib vs eval split such that:
      - 0 shared campaign_id between calib and eval across ALL tiers
      - eval Tier-A == 120, calib Tier-A >= 25
      - eval Tier-C == 120, calib Tier-C >= 25
    Uses subset-sum over campaign window counts; if exact 120 isn't hit by whole campaigns alone,
    keeps exact 120 eval windows and drops excess windows from the boundary campaign or
    moves excess to unused/trimmed so every campaign_id is strictly in calib OR eval.
    """
    rng = np.random.RandomState(seed)

    def solve_subset_exact(items, target):
        # items: list of (camp_id, count)
        # DP to find subset summing to target (or closest >= target)
        dp = {0: []}
        for cid, cnt in items:
            new_dp = dict(dp)
            for s, path in dp.items():
                ns = s + cnt
                if ns <= target + 20 and ns not in new_dp:
                    new_dp[ns] = path + [cid]
            dp = new_dp
            if target in dp:
                return set(dp[target])
        best_s = min((s for s in dp if s >= target), default=max(dp.keys()))
        return set(dp[best_s])

    # First partition Tier-A campaigns
    ta_counts = df_inc[df_inc["tier"] == "Tier-A"].groupby("campaign_id").size().to_dict()
    ta_items = sorted(ta_counts.items())
    rng.shuffle(ta_items)
    eval_a_camps = solve_subset_exact(ta_items, 120)
    cal_a_camps = set(ta_counts.keys()) - eval_a_camps

    # Partition Tier-C campaigns, respecting any campaign already assigned in Tier-A
    tc_counts = df_inc[df_inc["tier"] == "Tier-C"].groupby("campaign_id").size().to_dict()
    fixed_eval_c = {c for c in tc_counts if c in eval_a_camps}
    fixed_cal_c = {c for c in tc_counts if c in cal_a_camps}
    rem_c_items = [(c, cnt) for c, cnt in sorted(tc_counts.items()) if c not in fixed_eval_c and c not in fixed_cal_c]
    rng.shuffle(rem_c_items)
    needed_eval_c = 120 - sum(tc_counts[c] for c in fixed_eval_c)
    chosen_eval_c = solve_subset_exact(rem_c_items, max(0, needed_eval_c))
    eval_c_camps = fixed_eval_c | chosen_eval_c
    cal_c_camps = set(tc_counts.keys()) - eval_c_camps

    camp_to_split = {}
    for c in eval_a_camps | eval_c_camps:
        camp_to_split[c] = "eval"
    for c in cal_a_camps | cal_c_camps:
        camp_to_split[c] = "calib"

    # Assign Tier-B campaigns (20% calib, 80% eval) for any unassigned campaign
    tb_camps = sorted(df_inc[df_inc["tier"] == "Tier-B"]["campaign_id"].unique())
    unassigned_b = [c for c in tb_camps if c not in camp_to_split]
    rng.shuffle(unassigned_b)
    n_cal_b = max(1, int(round(0.20 * len(unassigned_b)))) if unassigned_b else 0
    for c in unassigned_b[:n_cal_b]:
        camp_to_split[c] = "calib"
    for c in unassigned_b[n_cal_b:]:
        camp_to_split[c] = "eval"

    df_inc["split"] = df_inc["campaign_id"].map(camp_to_split)

    # If eval Tier-A or eval Tier-C slightly exceeds 120, trim excess windows from eval (leaving campaign purely in eval)
    drop_indices = []
    for tier in ["Tier-A", "Tier-C"]:
        ev_idx = df_inc[(df_inc["tier"] == tier) & (df_inc["split"] == "eval")].index.tolist()
        if len(ev_idx) > 120:
            drop_indices.extend(ev_idx[120:])
    if drop_indices:
        df_inc = df_inc.drop(index=drop_indices).reset_index(drop=True)

    return df_inc


def main():
    df_inc = pd.read_csv(inc_path)
    events_by_win = {}
    with gzip.open(ev_path, "rt", encoding="utf-8") as gz:
        for line in gz:
            if not line.strip():
                continue
            ev = json.loads(line)
            events_by_win.setdefault(ev["window_id"], []).append(ev)

    df_tech, _, _, _ = load_attack()
    bench_df = get_canonical_benchmark()
    sigma_hashes = {
        hashlib.sha256(re.sub(r"\s+", " ", str(t)).strip().encode("utf-8")).hexdigest()
        for t in bench_df["text"].astype(str)
    }

    # 1. Probe 2 fix: drop any Tier-C window within 120s of an attack window in same (campaign_id, host)
    print("[1/4] Checking within-capture (campaign_id, host) attack-benign gap...")
    _, min_gap_before, bad_wids = compute_within_capture_gaps(df_inc)
    print(f"  [-] Before fix: min_within_capture_gap={min_gap_before}s, violating Tier-C windows={len(bad_wids)}")
    if bad_wids:
        df_inc = df_inc[~df_inc["window_id"].isin(bad_wids)].reset_index(drop=True)
        for wid in bad_wids:
            events_by_win.pop(wid, None)

    n_a = int((df_inc["tier"] == "Tier-A").sum())
    n_c = int((df_inc["tier"] == "Tier-C").sum())
    df_inc, events_by_win = replenish_pool(
        df_inc, events_by_win, sigma_hashes,
        need_a=max(0, 155 - n_a),
        need_c=max(0, 160 - n_c),
    )

    # 2. Lock campaign-disjoint calib vs eval split
    print("[2/4] Locking campaign-disjoint calib vs eval split (>=25+25 calib, 120+120 eval)...")
    df_inc = assign_exact_campaign_disjoint_split(df_inc, seed=42)
    valid_wids = set(df_inc["window_id"])
    events_by_win = {k: v for k, v in events_by_win.items() if k in valid_wids}

    cal_camps = set(df_inc[df_inc["split"] == "calib"]["campaign_id"])
    eval_camps = set(df_inc[df_inc["split"] == "eval"]["campaign_id"])
    assert len(cal_camps & eval_camps) == 0, "Campaign leakage between calib and eval!"

    cal_a = int(((df_inc["tier"] == "Tier-A") & (df_inc["split"] == "calib")).sum())
    ev_a = int(((df_inc["tier"] == "Tier-A") & (df_inc["split"] == "eval")).sum())
    cal_c = int(((df_inc["tier"] == "Tier-C") & (df_inc["split"] == "calib")).sum())
    ev_c = int(((df_inc["tier"] == "Tier-C") & (df_inc["split"] == "eval")).sum())
    assert cal_a >= 25 and ev_a == 120, f"Tier-A split mismatch: calib={cal_a}, eval={ev_a}"
    assert cal_c >= 25 and ev_c == 120, f"Tier-C split mismatch: calib={cal_c}, eval={ev_c}"

    df_inc.to_csv(inc_path, index=False)
    with gzip.open(ev_path, "wt", encoding="utf-8") as gz:
        for wid in df_inc["window_id"]:
            for ev in events_by_win.get(wid, []):
                gz.write(json.dumps(ev) + "\n")

    # Sync benign_sequences_real_120.csv with eval Tier-C (120 windows)
    ben_rows = []
    for wid in df_inc[(df_inc["tier"] == "Tier-C") & (df_inc["split"] == "eval")]["window_id"]:
        for er in events_by_win.get(wid, []):
            ben_rows.append({
                "sequence_id": er["window_id"],
                "event_id": er["event_id"] or f"EV-{er['event_idx']}",
                "timestamp": er["timestamp"],
                "raw_text": er["raw_text"],
            })
    pd.DataFrame(ben_rows).to_csv(ROOT / "artifacts" / "external" / "benign_sequences_real_120.csv", index=False)
    print(f"  [+] Locked: calib(A={cal_a}, C={cal_c}) | eval(A={ev_a}, C={ev_c}) | shared_campaigns=0")

    # 3. Table T1 & Datasheet
    print("[3/4] Generating per-corpus Table T1 & datasheet.json...")
    def med_iqr(series):
        if series.empty:
            return "0 [0, 0]"
        q25, q50, q75 = np.percentile(series, [25, 50, 75])
        return f"{q50:.0f} [{q25:.0f}, {q75:.0f}]"

    corpus_rows = []
    for corp in ["OTRF-Security-Datasets", "Splunk-Attack-Data"]:
        sub = df_inc[df_inc["corpus"] == corp]
        lic = "MIT" if "OTRF" in corp else "Apache-2.0"
        ta = sub[sub["tier"] == "Tier-A"]
        corpus_rows.append({
            "corpus": corp,
            "license": lic,
            "campaigns": int(sub["campaign_id"].nunique()),
            "hosts": int(sub["host"].nunique()),
            "events": int(sub["n_events"].sum()),
            "tier_a_ge3": int((ta["n_techniques"] >= 3).sum()),
            "tier_a_2": int((ta["n_techniques"] == 2).sum()),
            "tier_b": int((sub["tier"] == "Tier-B").sum()),
            "tier_c": int((sub["tier"] == "Tier-C").sum()),
            "med_iqr_events": med_iqr(sub["n_events"]),
            "calib_eval": f"{int((sub['split']=='calib').sum())} / {int((sub['split']=='eval').sum())}",
        })

    tier_stats = []
    for t in ["Tier-A", "Tier-B", "Tier-C"]:
        sub = df_inc[df_inc["tier"] == t]
        tier_stats.append({
            "tier": t,
            "windows": int(len(sub)),
            "events": int(sub["n_events"].sum()),
            "med_iqr_events": med_iqr(sub["n_events"]),
            "sec_noise_pct": round(float(sub["has_sec_relevant_noise"].mean() * 100.0), 1),
        })

    tex_lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Table T1: Per-Corpus Real Multi-Step Incident Corpus Datasheet (Zero Synthetic Composition).} Windows are segmented strictly by \texttt{(host, user, timestamp)} and partitioned into campaign-disjoint \texttt{calib} and \texttt{eval} splits.}",
        r"\label{tab:corpus_t1}",
        r"\begin{tabular}{llrrrrrrrrl}",
        r"\toprule",
        r"\textbf{Source Corpus} & \textbf{License} & \textbf{Camp.} & \textbf{Hosts} & \textbf{Events} & \textbf{Tier-A ($\ge$3)} & \textbf{Tier-A (2)} & \textbf{Tier-B (1)} & \textbf{Tier-C (0)} & \textbf{Med [IQR]} & \textbf{Calib/Eval} \\",
        r"\midrule",
    ]
    for r in corpus_rows:
        tex_lines.append(
            f"{r['corpus']} & {r['license']} & {r['campaigns']} & {r['hosts']} & {r['events']:,} & "
            f"{r['tier_a_ge3']} & {r['tier_a_2']} & {r['tier_b']} & {r['tier_c']} & {r['med_iqr_events']} & {r['calib_eval']} \\\\"
        )
    tex_lines.extend([
        r"\midrule",
        f"\\textbf{{Total}} & MIT / Apache-2.0 & \\textbf{{{df_inc['campaign_id'].nunique()}}} & "
        f"\\textbf{{{df_inc['host'].nunique()}}} & \\textbf{{{int(df_inc['n_events'].sum()):,}}} & "
        f"\\textbf{{{sum(r['tier_a_ge3'] for r in corpus_rows)}}} & \\textbf{{{sum(r['tier_a_2'] for r in corpus_rows)}}} & "
        f"\\textbf{{{sum(r['tier_b'] for r in corpus_rows)}}} & \\textbf{{{sum(r['tier_c'] for r in corpus_rows)}}} & "
        f"{med_iqr(df_inc['n_events'])} & {(df_inc['split']=='calib').sum()} / {(df_inc['split']=='eval').sum()} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        ""
    ])
    (LATEX_DIR / "table_t1_corpus_datasheet.tex").write_text("\n".join(tex_lines), encoding="utf-8")

    # 4. Leakage Probes
    print("[4/4] Computing Leakage Probes & asserting Probe 2 >= 120.0s...")
    shared_ch, min_within_gap, bad_after = compute_within_capture_gaps(df_inc)
    assert len(bad_after) == 0, f"Still found {len(bad_after)} Tier-C windows with <120s gap!"
    if min_within_gap is not None:
        assert min_within_gap >= 120.0, f"Probe 2 failed: {min_within_gap} < 120.0"

    tr, _, _ = group_split(bench_df, seed=7)
    mapper = HierarchicalMapper(df_tech, tr, alpha=0.65, C=8.0, auto_tune_alpha=True)
    name_by_aid = dict(zip(df_tech["attack_id"].astype(str).str.upper(), df_tech["name"].astype(str)))
    mask_names = sorted({n for n in name_by_aid.values() if len(n) >= 5}, key=len, reverse=True)
    mask_pat = re.compile(r"\b(?:" + "|".join(re.escape(n) for n in mask_names) + r")\b", re.IGNORECASE)

    eval_mal = df_inc[(df_inc["tier"].isin(["Tier-A", "Tier-B"])) & (df_inc["split"] == "eval")].head(150)
    hits_unmasked, hits_masked, total_eval = 0, 0, 0
    for _, r in eval_mal.iterrows():
        techs = set(json.loads(r["techniques"]))
        evs = events_by_win.get(r["window_id"], [])
        if not techs or not evs:
            continue
        doc = " ".join(e["raw_text"] for e in evs[:10])
        doc_masked = mask_pat.sub("[MASKED_TECH]", doc)
        p_raw = mapper.ranked(doc, top_k=1)[0]["attack_id"]
        p_msk = mapper.ranked(doc_masked, top_k=1)[0]["attack_id"]
        if p_raw in techs:
            hits_unmasked += 1
        if p_msk in techs:
            hits_masked += 1
        total_eval += 1

    top1_unmasked = round(hits_unmasked / max(1, total_eval), 4)
    top1_masked = round(hits_masked / max(1, total_eval), 4)

    test_hashes = {hashlib.sha256(e["raw_text"].encode("utf-8")).hexdigest() for evs in events_by_win.values() for e in evs}
    dup_sha256 = len(sigma_hashes & test_hashes)
    assert dup_sha256 == 0, f"Found {dup_sha256} duplicate SHA-256 hashes!"

    sigma_corpus_lower = " ".join(bench_df["text"].astype(str).str.lower().tolist())
    test_techs = {t for tj in df_inc["techniques"] for t in json.loads(tj)}
    verbatim_hits = sum(1 for aid in test_techs if name_by_aid.get(aid, "___").lower() in sigma_corpus_lower)

    probes = {
        "probe_1_lexical_overlap_tech_names_in_sigma": round(verbatim_hits / max(1, len(test_techs)), 4),
        "probe_1_masked_name_sensitivity_n": total_eval,
        "probe_1_top1_unmasked": top1_unmasked,
        "probe_1_top1_masked": top1_masked,
        "probe_1_masked_delta": round(top1_masked - top1_unmasked, 4),
        "probe_2_shared_capture_hosts_malicious_vs_benign": len(shared_ch),
        "min_within_capture_attack_benign_gap_seconds": round(float(min_within_gap), 1) if min_within_gap is not None else None,
        "probe_2_calib_eval_shared_campaigns": len(cal_camps & eval_camps),
        "probe_3_duplicate_sha256_sigma_vs_corpus": dup_sha256,
    }
    (CORPUS_DIR / "leakage_probes.json").write_text(json.dumps(probes, indent=2), encoding="utf-8")

    datasheet = {
        "per_corpus_table_t1": corpus_rows,
        "per_tier_stats": tier_stats,
        "leakage_probes": probes,
    }
    (CORPUS_DIR / "datasheet.json").write_text(json.dumps(datasheet, indent=2), encoding="utf-8")

    print("=" * 80)
    print("LEAKAGE PROBES:")
    print(json.dumps(probes, indent=2))
    print("=" * 80)


if __name__ == "__main__":
    main()
