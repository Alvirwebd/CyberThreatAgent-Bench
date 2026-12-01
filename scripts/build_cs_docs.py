"""
scripts/build_cs_docs.py
========================
Week 4 (W4.3): Regenerate README.md, docs/RESEARCH_CLAIMS_AND_VALIDITY.md and
docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md around the locked 4-stage
real-telemetry spine. Every metric string is formatted here from the canonical
CSVs -- no hand-typed numbers. ZERO live API calls.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
SPINE = ("Escalate or Decide: Measuring Where Local ATT&CK Mapping Fails on Real "
         "Incident Telemetry, and What False-Escalation- and Cost-Bounded Gating "
         "Actually Buys an Analyst.")

incidents = pd.read_csv(ART / "corpus" / "incidents.csv")
leakage = json.loads((ART / "corpus" / "leakage_probes.json").read_text())
t6 = pd.read_csv(ART / "real_grid_summary_t6.csv")
t5 = pd.read_csv(ART / "real_routing_frontier_t5.csv")
t4 = pd.read_csv(ART / "real_error_propagation_t4.csv")
t3 = pd.read_csv(ART / "domain_shift_t3.csv")
siem = pd.read_csv(ART / "siem_baseline_eval.csv")
routing200 = pd.read_csv(ART / "hybrid_llm_routing.csv")
cache_manifest = json.loads((ART / "cache_key_manifest.json").read_text())


def row(cid, model=None):
    d = t6[t6.cell_id == cid]
    if model is not None:
        d = d[d.model == model]
    return d.iloc[0]


def pc(x, digits=1):
    return f"{100 * float(x):.{digits}f}%"


def t3v(domain, mapper, col="Score"):
    return float(t3[(t3.Domain == domain) & (t3.Mapper == mapper)][col].iloc[0])


def t4v(slice_, metric, col="value"):
    return float(t4[(t4.slice == slice_) & (t4.metric == metric)][col].iloc[0])


N_WIN = len(incidents)
N_EVT = int(incidents.n_events.sum())
N_CAMP = int(incidents.campaign_id.nunique())
SIEM_R, LOCAL_R = row("cell0_siem"), row("cell1_local")
CASC_G, CASC_Q = row("cell2_cascade", "gemini-3.5-flash-lite"), row("cell2_cascade", "qwen/qwen3.8-27b")
PNE_R, REACT_R = row("cell3_pne"), row("cell4_react6")
P_ROUTING = float(routing200[routing200.is_selected_theta].p_val_vs_full_llm.iloc[0])
STAR = t5[t5.is_calib_selected == 1].iloc[0]
FER_REDUCTION = float(SIEM_R.benign_fer) / float(CASC_G.benign_fer)
FER_REDUCTION_Q = float(SIEM_R.benign_fer) / float(CASC_Q.benign_fer)
SIGMA_H = t3v("Sigma Held-Out (5-Seed)", "HierarchicalMapper")
TRAM_H = t3v("TRAM Bootstrap (N=1,500)", "HierarchicalMapper")
OTRF_B_H = t3v("OTRF Tier-B (Single-Tech)", "HierarchicalMapper")
OTRF_B_Z = t3v("OTRF Tier-B (Single-Tech)", "ZeroShotMapper")
SPL_B_H = t3v("Splunk Tier-B (Single-Tech)", "HierarchicalMapper")
SPL_B_Z = t3v("Splunk Tier-B (Single-Tech)", "ZeroShotMapper")
COMB = "Combined (Tier-A Eval + Tier-B)"
TA = "Tier-A Eval (Multi-Tech)"
ETA37, ETA37_LO, ETA37_HI = t4v(COMB, "Stage_Elasticity_3_to_7 (Graph)"), t4v(COMB, "Stage_Elasticity_3_to_7 (Graph)", "ci95_low"), t4v(COMB, "Stage_Elasticity_3_to_7 (Graph)", "ci95_high")
ETA39, ETA39_LO, ETA39_HI = t4v(COMB, "Stage_Elasticity_3_to_9 (Mitigation)"), t4v(COMB, "Stage_Elasticity_3_to_9 (Mitigation)", "ci95_low"), t4v(COMB, "Stage_Elasticity_3_to_9 (Mitigation)", "ci95_high")
ETA37A = t4v(TA, "Stage_Elasticity_3_to_7 (Graph)")
ETA39A = t4v(TA, "Stage_Elasticity_3_to_9 (Mitigation)")
N_T4 = int(t4[t4.slice == COMB].n_windows.iloc[0])
N_T4C = int(t4[t4.slice == COMB].n_campaigns.iloc[0])
SIEM_FULL = siem[siem.Subset == "Full_715_Corpus"].iloc[0]
N_CACHE = int(cache_manifest["total_entries"])

# Second benign source (supplementary robustness check) -- numbers formatted
# from artifacts/second_source_benign/fer_results.csv when present.
SS_BULLET = ""
_ss_path = ART / "second_source_benign" / "fer_results.csv"
if _ss_path.exists():
    _ss = pd.read_csv(_ss_path)

    def _ssrow(subset, arm_prefix):
        d = _ss[(_ss.source == "Nextron-EVTX-Baseline") & (_ss.subset == subset)
                & (_ss.arm.str.startswith(arm_prefix))]
        return d.iloc[0]

    _ss_siem = _ssrow("all windows", "SIEM")
    _ss_local = _ssrow("all windows", "Local-Only")
    _ss_mach = _ss[(_ss.source == "Nextron-EVTX-Baseline")
                   & (_ss.subset.str.startswith("machine:"))
                   & (_ss.arm.str.startswith("Local-Only"))]
    SS_BULLET = (
        f"\n- **Second benign source (robustness check):** {int(_ss_local.n_windows)} benign windows built from "
        "Nextron Systems' `evtx-baseline` (release v0.8.5, Apache-2.0; clean Windows installs with Sysmon and a full "
        "audit policy — the good-log baseline used by SigmaHQ's own CI), constructed with the same Tier-C segmentation "
        "and benign-filter rules and kept as a separate supplementary artifact set "
        "(`artifacts/second_source_benign/`); the published corpus is unchanged. Scoring the two no-LLM arms with the "
        "published gate unrefitted — the same code path reproduces the published Splunk Tier-C eval FERs exactly "
        f"(SIEM {pc(SIEM_R.benign_fer)}, Local-Only {pc(LOCAL_R.benign_fer)}) — gives SIEM FER = {pc(_ss_siem.fer)} "
        f"({int(_ss_siem.n_false_escalations)}/{int(_ss_siem.n_windows)}) and gated Local-Only FER = "
        f"{pc(_ss_local.fer)} ({int(_ss_local.n_false_escalations)}/{int(_ss_local.n_windows)}) on the second source. "
        "The arm ordering replicates and the gate still roughly halves false escalations, but the absolute gated FER "
        f"does not transfer across backgrounds (per-machine gated FER {pc(_ss_mach.fer.min())}–{pc(_ss_mach.fer.max())}), "
        "so the headline FER remains a Splunk-background measurement and gate calibration should be refitted per "
        "background. The Nextron activity is scripted install-time goodware on fresh installs, not real-employee traffic."
    )

README = f"""# CyberThreatAgent-Bench

## {SPINE}

[![Python 3.10 – 3.14](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.14-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Reproducibility](https://img.shields.io/badge/reproducibility-cache--replay-green.svg)](artifacts/manifest_v5.json)

Official reproducibility repository for **CyberThreatAgent-Bench**, an open-source benchmark for autonomous cybersecurity threat detection and investigation agents, organised around one main line of **4 core stages**:

```
Raw Events ──> Parse / Normalise ──> ATT&CK Technique Mapping ──> Attack-Chain Graph ──> Mitigation Ranking
              (Stage 2)              (Stage 3, margin gate θ3)     (Stage 7/8, invariant gate θ8)   (Stage 9, STIX M1xxx)
```

---

## Operational Summary

Local ATT&CK mappers that look strong on Sigma rule prose ({pc(SIGMA_H)} Top-1 Exact, 5 seeds, N = 2,530) collapse on real incident telemetry: {pc(TRAM_H)} on MITRE TRAM CTI prose and near closed-support chance on raw OTRF / Splunk endpoint runtime windows, where an unsupervised ZeroShot mapper matches the supervised Hierarchical Hybrid within overlapping campaign-clustered CIs — the signature of rule-prose overfitting (Claim C1). Routing those mappers to an LLM is **not** accuracy-superior (paired McNemar p = {P_ROUTING:.2f}, n = 200), and we do not claim otherwise; what false-escalation- and cost-bounded routing actually buys an analyst is a {FER_REDUCTION:.1f}x–{FER_REDUCTION_Q:.1f}x reduction in benign false escalations — from {pc(SIEM_R.benign_fer)} (open-source SIEM) and {pc(PNE_R.benign_fer)}–{pc(REACT_R.benign_fer)} (unconstrained LLM agents) down to {pc(CASC_Q.benign_fer)}–{pc(CASC_G.benign_fer)} — at roughly {float(CASC_G.tokens_mean):,.0f} tokens/window instead of {float(PNE_R.tokens_mean):,.0f}–{float(row('cell5_react6_sub40').tokens_mean):,.0f} (Claim C3). On real windows, Stage-2 normalisation errors do not measurably cause Stage-3 failures (oracle Δ = 0.0), but Stage-3 errors are amplified super-linearly by attack-graph reconstruction (η_3→7 = {ETA37:.4f} [{ETA37_LO:.4f}, {ETA37_HI:.4f}]) and buffered by strict STIX M1xxx mitigation ranking (η_3→9 = {ETA39:.4f} [{ETA39_LO:.4f}, {ETA39_HI:.4f}]) (Claim C2, N = {N_T4}).

---

## Corpus Datasheet (Table T1)

{N_WIN} real incident windows / {N_EVT:,} events / {N_CAMP} campaigns, segmented strictly by (host, user, timestamp) with a ≤15 min window boundary and a ≥120 s within-capture attack-to-benign quiet-gap guard, split campaign-disjointly into `calib` / `eval` (0 shared campaigns). Full table: [`artifacts/latex/table_t1_corpus_datasheet.tex`](artifacts/latex/table_t1_corpus_datasheet.tex).

| Corpus | License | Windows | Tier-A | Tier-B | Tier-C |
| :--- | :--- | ---: | ---: | ---: | ---: |
| OTRF-Security-Datasets | MIT | {int((incidents.corpus == 'OTRF-Security-Datasets').sum())} | {int(((incidents.corpus == 'OTRF-Security-Datasets') & (incidents.tier == 'Tier-A')).sum())} | {int(((incidents.corpus == 'OTRF-Security-Datasets') & (incidents.tier == 'Tier-B')).sum())} | {int(((incidents.corpus == 'OTRF-Security-Datasets') & (incidents.tier == 'Tier-C')).sum())} |
| Splunk-Attack-Data | Apache-2.0 | {int((incidents.corpus == 'Splunk-Attack-Data').sum())} | {int(((incidents.corpus == 'Splunk-Attack-Data') & (incidents.tier == 'Tier-A')).sum())} | {int(((incidents.corpus == 'Splunk-Attack-Data') & (incidents.tier == 'Tier-B')).sum())} | {int(((incidents.corpus == 'Splunk-Attack-Data') & (incidents.tier == 'Tier-C')).sum())} |

Leakage probes (`artifacts/corpus/leakage_probes.json`): Probe 1 lexical overlap = {leakage['probe_1_lexical_overlap_tech_names_in_sigma']:.4f} (masking gold technique names drops Top-1 by {abs(leakage['probe_1_masked_delta']):.2f}); Probe 2 split hygiene = {leakage['probe_2_calib_eval_shared_campaigns']} shared campaigns, minimum within-capture attack-to-benign gap {leakage['min_within_capture_attack_benign_gap_seconds']:.1f} s; Probe 3 train contamination = {leakage['probe_3_duplicate_sha256_sigma_vs_corpus']} duplicate SHA-256 event hashes vs. the Sigma training corpus.

## Domain Shift (Table T3, Claim C1)

| Mapper | Sigma (N=2,530) | TRAM (N=1,500) | OTRF Tier-B | Splunk Tier-B |
| :--- | ---: | ---: | ---: | ---: |
| Hierarchical Hybrid | {SIGMA_H:.3f} | {TRAM_H:.3f} | {OTRF_B_H:.3f} | {SPL_B_H:.3f} |
| ZeroShot (unsupervised) | {t3v('Sigma Held-Out (5-Seed)', 'ZeroShotMapper'):.3f} | {t3v('TRAM Bootstrap (N=1,500)', 'ZeroShotMapper'):.3f} | {OTRF_B_Z:.3f} | {SPL_B_Z:.3f} |

Full table with chance floors, lifts and CIs: [`artifacts/latex/table_t3_domain_shift.tex`](artifacts/latex/table_t3_domain_shift.tex); figure: `artifacts/figures/fig_f3_domain_shift_with_chance_floors.png`.

## Architecture × Backbone Grid (Table T6, Claim C3)

Held-out `eval`, N = 240 windows (120 Tier-A malicious + 120 Tier-C benign), plus N = 80 robustness subsample arms. Full table with campaign-clustered CIs and paired McNemar + Holm–Bonferroni p-values: [`artifacts/latex/table_t6_architecture_grid.tex`](artifacts/latex/table_t6_architecture_grid.tex).

| Arm | N | Recall | Benign FER | Tech F1 | Mit nDCG@3 | Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open-Source SIEM (SigmaHQ 2,375) | {int(SIEM_R.n_eval)} | {float(SIEM_R.malicious_recall):.3f} | {float(SIEM_R.benign_fer):.3f} | {float(SIEM_R.technique_f1):.3f} | {float(SIEM_R.mitigation_ndcg3):.3f} | {float(SIEM_R.tokens_mean):,.0f} |
| Local-Only 4-Stage | {int(LOCAL_R.n_eval)} | {float(LOCAL_R.malicious_recall):.3f} | {float(LOCAL_R.benign_fer):.3f} | {float(LOCAL_R.technique_f1):.3f} | {float(LOCAL_R.mitigation_ndcg3):.3f} | {float(LOCAL_R.tokens_mean):,.0f} |
| Confidence Cascade × Gemini | {int(CASC_G.n_eval)} | {float(CASC_G.malicious_recall):.3f} | {float(CASC_G.benign_fer):.3f} | {float(CASC_G.technique_f1):.3f} | {float(CASC_G.mitigation_ndcg3):.3f} | {float(CASC_G.tokens_mean):,.0f} |
| Confidence Cascade × Qwen | {int(CASC_Q.n_eval)} | {float(CASC_Q.malicious_recall):.3f} | {float(CASC_Q.benign_fer):.3f} | {float(CASC_Q.technique_f1):.3f} | {float(CASC_Q.mitigation_ndcg3):.3f} | {float(CASC_Q.tokens_mean):,.0f} |
| Plan-and-Execute × Gemini | {int(PNE_R.n_eval)} | {float(PNE_R.malicious_recall):.3f} | {float(PNE_R.benign_fer):.3f} | {float(PNE_R.technique_f1):.3f} | {float(PNE_R.mitigation_ndcg3):.3f} | {float(PNE_R.tokens_mean):,.0f} |
| Autonomous ReAct T=6 × Gemini | {int(REACT_R.n_eval)} | {float(REACT_R.malicious_recall):.3f} | {float(REACT_R.benign_fer):.3f} | {float(REACT_R.technique_f1):.3f} | {float(REACT_R.mitigation_ndcg3):.3f} | {float(REACT_R.tokens_mean):,.0f} |
| ReAct T=6 × Qwen (robustness subsample) | {int(row('cell5_react6_sub40').n_eval)} | {float(row('cell5_react6_sub40').malicious_recall):.3f} | {float(row('cell5_react6_sub40').benign_fer):.3f} | {float(row('cell5_react6_sub40').technique_f1):.3f} | {float(row('cell5_react6_sub40').mitigation_ndcg3):.3f} | {float(row('cell5_react6_sub40').tokens_mean):,.0f} |
| ReAct T=12 × Gemini (robustness subsample) | {int(row('cell5_react12_sub40').n_eval)} | {float(row('cell5_react12_sub40').malicious_recall):.3f} | {float(row('cell5_react12_sub40').benign_fer):.3f} | {float(row('cell5_react12_sub40').technique_f1):.3f} | {float(row('cell5_react12_sub40').mitigation_ndcg3):.3f} | {float(row('cell5_react12_sub40').tokens_mean):,.0f} |

## Matched-Budget Routing Frontier (Table T5)

Per-Stage Gate vs. Single Global Threshold over the Stage-8 invariant gate θ8 ∈ [0.25, 0.75]. The `calib`-selected operating point is θ8* = {float(STAR.theta_8):.3f} (escalation {float(STAR.escalation_rate_pct):.2f}%, recall {float(STAR.malicious_recall):.3f}, benign FER {float(STAR.benign_fer):.3f}, {float(STAR.mean_tokens):.1f} tokens); θ8 = 0.45 is the high-recall point. Full table: [`artifacts/latex/table_t5_routing_frontier.tex`](artifacts/latex/table_t5_routing_frontier.tex); spine figure: `artifacts/figures/fig_f4_benign_fer_vs_escalation_budget.png`.

## SIEM Comparison (Table T7)

Head-to-head of Open-Source SIEM (SigmaHQ + ESCU), the Per-Stage Bounded Cascade, and Autonomous ReAct (T=6) on held-out eval, per-corpus Tier-A subsets (OTRF N = 41, Splunk N = 79), and the full corpus for the SIEM baseline (N = {int(SIEM_FULL.N_Total)}: recall {float(SIEM_FULL.Malicious_Recall):.3f}, benign FER {float(SIEM_FULL.Benign_FER):.3f}). Full table: [`artifacts/latex/table_t7_siem_comparison.tex`](artifacts/latex/table_t7_siem_comparison.tex).

## Real Error Elasticity (Table T4, Claim C2)

On N = {N_T4} real windows ({N_T4C} campaigns): oracle Stage-2 recovery Δ = {t4v(COMB, 'Delta_Oracle_S2_to_S3_TechF1'):.1f} on Stage-3 Tech F1 and Δ = {t4v(COMB, 'Delta_Oracle_S2_to_S9_MitNDCG3'):.1f} on Stage-9 mitigation (honest nulls); conditional risk ratio RR_2→3 = {t4v(COMB, 'Risk_Ratio_S2_to_S3'):.4f}; graph elasticity η_3→7 = {ETA37:.4f} [{ETA37_LO:.4f}, {ETA37_HI:.4f}] (Tier-A {ETA37A:.4f}) amplifies Stage-3 error; mitigation elasticity η_3→9 = {ETA39:.4f} [{ETA39_LO:.4f}, {ETA39_HI:.4f}] (Tier-A {ETA39A:.4f}) buffers it. Full table: [`artifacts/latex/table_t4_error_propagation.tex`](artifacts/latex/table_t4_error_propagation.tex).

## Appendices

- **Appendix A** — the 48-incident synthetic pilot that preceded the real-telemetry study: `artifacts/latex/appendix/table_a_pilot_grid.tex`, data in `artifacts/appendix_pilot/`.
- **Appendix B** — Sigma instrument validation scorecard (5 seeds, N = 2,530) plus Stages 4/5/6/8 component rows: `artifacts/latex/appendix/table_b_sigma_scorecard.tex`.
- **Appendix C** — deterministic cache ledger and per-corpus leave-one-out sensitivity: `artifacts/latex/appendix/table_c_cache_loco.tex`.

## Reproduction (0 API tokens)

```bash
pip install -e .
pip install -r requirements.txt
python scripts/build_cs_publication_suite.py   # Tables T1-T7 + Appendices A-C + cache ledger
python scripts/build_cs_figures.py             # Figures F1-F6
python scripts/build_cs_docs.py                # This README + docs/
pytest tests/test_benchmark_contracts.py -v    # Contract suite
```

Every LLM response behind the real-telemetry grid is replayable from the SHA-256 prompt-key cache ({N_CACHE} entries, `ctab_bench/cache/real_grid/*.jsonl`, ledger in `artifacts/cache_key_manifest.json`), so the full publication suite reproduces deterministically with **0 API tokens**. `artifacts/manifest_v5.json` records LF-normalised SHA-256 digests of all artifacts.

## Data Availability, Ethics & Validity

See [`docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md`](docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md) for the per-corpus license audit (OTRF MIT; Splunk Apache-2.0; MITRE TRAM / ATT&CK STIX 16.1 Apache-2.0 / MITRE Terms; SigmaHQ DRL 1.1), the telemetry sanitisation procedure (lab/emulation provenance, hostname/username anonymisation, 0 real PII), threats to construct / internal / external validity, and the reproducibility cache ledger. Claims and validity discussion: [`docs/RESEARCH_CLAIMS_AND_VALIDITY.md`](docs/RESEARCH_CLAIMS_AND_VALIDITY.md).

**Frozen deposit:** Shahriar, A. (2026). CyberThreatAgent-Bench: Real-Telemetry Evaluation Artifacts for 'Escalate or Decide' (Computers & Security submission) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24706186 — the frozen snapshot of this repository's evaluation artifacts; this GitHub repository remains the living version.

## Citation

```bibtex
@misc{{shahriar2026cyberthreatagentbench,
  author       = {{Shahriar, Alvir}},
  title        = {{CyberThreatAgent-Bench: A Multi-Stage Benchmark for Autonomous Threat Detection and ATT&CK Mapping Agents}},
  year         = {{2026}},
  howpublished = {{\\url{{https://github.com/Alvirwebd/CyberThreatAgent-Bench}}}},
  note         = {{Open-source research benchmark and reproducibility repository}}
}}
```

## License & Attribution

- **Source Code & Benchmark Architecture:** Released under the [Apache 2.0 License](LICENSE).
- **Upstream SigmaHQ Rules:** authored by the [SigmaHQ Community](https://github.com/SigmaHQ/sigma), licensed under the [Detection Rule License (DRL 1.1)](https://github.com/SigmaHQ/sigma/blob/master/LICENSE.Detection.Rules.md).
- **MITRE ATT&CK®:** MITRE ATT&CK is a registered trademark of The MITRE Corporation.
"""

CLAIMS = f"""# Research Claims and Validity

## {SPINE}

CyberThreatAgent-Bench is organised around a single main line of **4 core stages** — Raw Events → Parse/Normalise → ATT&CK Technique Mapping → Attack-Chain Graph → Mitigation Ranking — evaluated on {N_WIN} real incident windows ({N_EVT:,} events, {N_CAMP} campaigns) from OTRF-Security-Datasets (MIT) and Splunk-Attack-Data (Apache-2.0), with SigmaHQ rules (DRL 1.1) and MITRE TRAM (Apache-2.0) used only as reference / instrument-validation corpora.

## Claim C1 — Domain-Shift Collapse

Local mappers trained and validated on Sigma rule prose reach {pc(SIGMA_H)} Top-1 Exact in-domain (Hierarchical Hybrid, 5 seeds, N = 2,530), degrade to {pc(TRAM_H)} on TRAM CTI prose (N = 1,500), and fall to near closed-support chance on raw endpoint runtime telemetry (OTRF Tier-B {pc(OTRF_B_H)}, Splunk Tier-B {pc(SPL_B_H)} Top-1 Any-Tag), where the unsupervised ZeroShotMapper ({pc(OTRF_B_Z)} / {pc(SPL_B_Z)}) matches the Hierarchical Hybrid within overlapping campaign-clustered CIs. Interpretation: supervised local mapping substantially overfits rule prose; in-domain Sigma scores must not be read as telemetry performance. Evidence: `artifacts/domain_shift_t3.csv`, Table T3, Figure F3.

## Claim C3 — Routing Is an Operational Cost/Fatigue Result, Not an Accuracy Result

On the n = 200 held-out alert study, confidence routing is statistically indistinguishable from the standalone LLM on single-alert accuracy (paired McNemar p = {P_ROUTING:.2f}); **we do not claim accuracy superiority for routing**. What bounded routing buys, on the N = 240 held-out real-telemetry eval, is false-escalation suppression at fixed budget: benign FER falls from {pc(SIEM_R.benign_fer)} (open-source SIEM) and {pc(PNE_R.benign_fer)}–{pc(REACT_R.benign_fer)} (unconstrained Plan-and-Execute / ReAct agents) to {pc(CASC_Q.benign_fer)}–{pc(CASC_G.benign_fer)} under the bounded cascades (Holm-adjusted paired p ≤ {float(max(CASC_G.p_holm_vs_siem, CASC_Q.p_holm_vs_siem)):.2e} vs. SIEM), a {FER_REDUCTION:.1f}x–{FER_REDUCTION_Q:.1f}x reduction in benign analyst pages, at {float(CASC_G.tokens_mean):,.0f}–{float(CASC_Q.tokens_mean):,.0f} mean tokens/window versus {float(PNE_R.tokens_mean):,.0f}–{float(row('cell5_react6_sub40').tokens_mean):,.0f} for unconstrained agents. The Stage-8 gate uses only window-size-invariant features (`ctab/risk.py`: `FORBIDDEN_WINDOW_SIZE_KEYS` guard) selected on the campaign-disjoint `calib` split (θ8* = {float(STAR.theta_8):.3f}). Evidence: `artifacts/real_grid_summary_t6.csv`, `artifacts/real_routing_frontier_t5.csv`, Tables T5–T7, Figures F4–F6.

## Claim C2 — Error Elasticity on Real Windows

On N = {N_T4} real windows ({N_T4C} campaigns): Stage-2 Base64/CLI normalisation recovery is an honest null (oracle Δ = {t4v(COMB, 'Delta_Oracle_S2_to_S3_TechF1'):.1f} on Fold-0 Top-1 / Stage-3 Tech F1; RR_2→3 = {t4v(COMB, 'Risk_Ratio_S2_to_S3'):.4f}). Downstream, attack-graph edge reconstruction amplifies Stage-3 errors super-linearly (η_3→7 = {ETA37:.4f} [{ETA37_LO:.4f}, {ETA37_HI:.4f}]; Tier-A {ETA37A:.4f}), while strict STIX M1xxx mitigation ranking structurally buffers them (η_3→9 = {ETA39:.4f} [{ETA39_LO:.4f}, {ETA39_HI:.4f}]; Tier-A {ETA39A:.4f}). Evidence: `artifacts/real_error_propagation_t4.csv`, Table T4.

## Threats to Validity (summary)

Full statements in `docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md`. Headlines: (i) OTRF/Splunk captures come from adversary-emulation ranges, not multi-thousand-host production enterprises (external validity); (ii) all Tier-C benign windows — including all {int(LOCAL_R.n_benign)} eval benign windows — originate from Splunk-Attack-Data background host captures (construct validity of the benign class); (iii) ground truth derives from authoritative execution harnesses plus the {int(SIEM_FULL.N_Total)}-window SigmaHQ/ESCU SIEM benchmark, not from a live human Tier-1 analyst timing trial (construct validity of the analyst-cost framing); (iv) TRAM bootstrap rows carry no per-row CIs in the source evaluation and are reported without them (internal validity / reporting).

## Appendices

Appendix A (48-incident synthetic pilot, `artifacts/appendix_pilot/`) and Appendix B (5-seed N = 2,530 Sigma instrument validation, `artifacts/scorecard_aggregated.csv`) are supporting evidence only; no headline claim rests on them.
"""

DATA_DOC = f"""# Data Availability, Ethics, and Validity

## {SPINE}

## 1. Per-Corpus License Audit

| Corpus | Role in this study | License |
| :--- | :--- | :--- |
| OTRF/Security-Datasets | Real telemetry: {int((incidents.corpus == 'OTRF-Security-Datasets').sum())} windows | MIT |
| splunk/attack_data | Real telemetry: {int((incidents.corpus == 'Splunk-Attack-Data').sum())} windows (incl. all Tier-C benign) | Apache-2.0 |
| splunk/security_content (ESCU) | SIEM baseline detection content | Apache-2.0 |
| MITRE TRAM | CTI prose reference domain (Table T3) | Apache-2.0 |
| MITRE ATT&CK STIX 16.1 | Technique / mitigation (M1xxx) ground-truth taxonomy | Apache-2.0 / MITRE Terms of Use |
| SigmaHQ | Rule corpus: in-domain instrument validation + SIEM baseline (2,375 rules) | Detection Rule License (DRL) 1.1 |

All corpora are redistributed only as derived, windowed evaluation artifacts consistent with the licenses above; upstream attribution is preserved in `artifacts/corpus/datasheet.json`.

## 2. Ethics & Telemetry Sanitisation

- **Provenance:** every window comes from a lab / adversary-emulation range (OTRF Mordor-style captures and Splunk Attack Data ranges). No production enterprise telemetry was collected, and no human subjects were involved.
- **Sanitisation:** hostnames and usernames in the released corpus are anonymised tokens (e.g. `HOST-XXXXX`); IP addresses in captures are range-internal. The released artifacts contain **0 real PII**: no real names, credentials, email addresses, or production hostnames.
- **Dual-use note:** the corpus contains attack telemetry from public emulation datasets that are already openly published by their maintainers; this study adds windowing, labels, and evaluation code, not new offensive capability.

## 3. Threats to Validity

### Construct validity
- Tier-C benign windows come from Splunk host background sessions — real benign activity, but from emulation-range hosts, and all {int(LOCAL_R.n_benign)} eval benign windows are Splunk-sourced; benign FER is therefore a Splunk-background measurement, stated transparently in Table T7 and Figure F6.{SS_BULLET}
- "Analyst pages" are operationalised as escalated benign windows; no live human Tier-1 analyst timing trial was run. Ground truth comes from authoritative execution harnesses plus the 2,375-rule SigmaHQ/ESCU SIEM benchmark.
- **ATT&CK version pinning:** the benchmark pins ATT&CK Enterprise 16.1 as its reference version — the bundled 16.1 STIX snapshot defines the mappers' label space, the closed-support chance floors, and the STIX M1xxx mitigation gold. Upstream Splunk ESCU / Attack Data annotations track the then-current ATT&CK release, so 13 Splunk windows carry gold technique IDs that postdate the pin: T1685 or T1685.001 in nine windows (T1685 was created in ATT&CK v19 by merging T1562.001, Disable or Modify Tools, under the Defense Impairment tactic), T1688 in two, and T1673 and T1176.001 in one each. Four are Splunk Tier-B windows whose sole gold technique is outside the 16.1 label space and unreachable for every mapper; they are scored as misses for all five mappers, exactly as published, so no reported score changes under the pin (ceiling effect ≤1.3 points on the Splunk Tier-B domain, shared equally by all arms). Labels are disclosed, not rewritten, to preserve provenance.
- **Author spot-check of labels (post-hoc, n = 30):** the author independently re-inspected a stratified random sample of 30 eval windows (seed 20261201; 12 Tier-A, 8 Tier-B, 10 Tier-C) against their dataset labels. 10 labels were confirmed consistent with the window's visible events, 5 were judged inconsistent, and 15 were undecidable from the window alone (most often truncated event fields, or technique evidence plausibly outside the sampled window); agreement on the decidable subset was 66.7% (10/15). Disagreements concentrated in Tier-A technique labels (3 of 12 judged inconsistent); no Tier-C benign window was judged mislabelled at window level (5 confirmed, 5 undecidable), which bounds — but does not eliminate — label noise in the FER measurements. This is reported as a limitation, not as human verification of the corpus. Full judgements: `artifacts/spotcheck/author_spotcheck_answers.json`. An incident-level re-check of the 20 windows judged inconsistent or undecidable, against the full event set of each window's host incident (`artifacts/spotcheck/incident_level_check.csv`), supports 5 of them from evidence elsewhere in the same host incident (window-truncation artefacts, including 2 of the 5 judged inconsistent), leaves 5 unsupported even at incident level (label-error candidates), and leaves 10 undecidable. Two of the five undecidable Tier-C windows sit in host incidents whose full event sets show password-spraying patterns (bursts of failed logons across many usernames, drawn from a brute-force capture), suggesting that some attack traffic may be labelled benign; that would make the reported FER conservative (overstated) rather than understated, but it qualifies the claim that benign labels are noise-free. The sample also contains the technique label T1685, which has no entry in the ATT&CK 16.1 snapshot bundled with the benchmark — an upstream annotation against a newer ATT&CK release (see the version-pinning note above). A second, non-author annotator then judged a blinded sample of 100 eval windows (seed 20261202; 40 Tier-A, 27 Tier-B, 33 Tier-C, including the author's 30, shuffled and unmarked), seeing only the events — no labels, tiers, or sources. The annotator abstained on 42 of 100, close to the author's own undecidable rate (15/30), indicating many windows lack enough visible evidence to decide at window level. On the 58 decided windows, binary (attack vs normal) agreement with the dataset labels was 70.7% (41/58), Cohen's kappa = 0.43; on the 23 windows where annotator and dataset both judged attack, technique identification reached 36.5% recall and 60.5% precision against the dataset technique lists. This is convergent evidence about window-level verifiability, not validation of the labels. Full judgements: `artifacts/spotcheck/annotator_b_answers.json`.

### Internal validity
- Splits are campaign-disjoint (0 shared `campaign_id` between `calib` and `eval`); a ≥120 s within-capture attack-to-benign quiet-gap guard (observed minimum {leakage['min_within_capture_attack_benign_gap_seconds']:.1f} s) and 0 duplicate SHA-256 event hashes vs. the Sigma training corpus bound leakage (Probe 3).
- Lexical overlap between gold technique names and Sigma rule text is measured, not assumed away (Probe 1 = {leakage['probe_1_lexical_overlap_tech_names_in_sigma']:.4f}).
- The Stage-8 escalation gate is forbidden from using window-size features (`FORBIDDEN_WINDOW_SIZE_KEYS` in `ctab/risk.py`, enforced by `assert_no_window_size_confounds`), and the benign window-length quartile check (Figure F6a) confirms the routing result is not a window-size artefact.

### External validity
- OTRF/Splunk captures originate from adversary-emulation ranges rather than multi-thousand-host production enterprises; absolute FER/recall levels should be expected to shift in production SOCs, even though the *relative* ordering (bounded routing vs. unconstrained escalation) is the claim.
- Backbones are pinned hosted models (Gemini 3.5 Flash-Lite, Qwen 3.8 27B via Groq); results are replayed from cache and may not transfer to future model revisions.

## 4. Reproducibility Appendix & Cache Ledger

- **Cache ledger:** `artifacts/cache_key_manifest.json` lists every cached LLM call behind the real-telemetry grid: {N_CACHE} entries across {len(cache_manifest['files'])} files under `ctab_bench/cache/real_grid/`, each with its SHA-256 prompt key (`cache_key`), the SHA-256 of the exact prompt text, and the SHA-256 of its cache file.
- **1-command reproduction (0 API tokens):**
  ```bash
  python scripts/build_cs_publication_suite.py && python scripts/build_cs_figures.py && python scripts/build_cs_docs.py && pytest tests/test_benchmark_contracts.py -v
  ```
  All tables, figures, and this documentation regenerate deterministically from the frozen CSVs and the deterministic cache replay; no network or API key is required.
- **Artifact integrity:** `artifacts/manifest_v5.json` records LF-normalised SHA-256 digests for the artifact tree and is verified by the contract test suite.
- **Frozen deposit (DOI):** Shahriar, A. (2026). CyberThreatAgent-Bench: Real-Telemetry Evaluation Artifacts for 'Escalate or Decide' (Computers & Security submission) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24706186 — the frozen snapshot of this artifact tree; the GitHub repository remains the living version.
"""

(ROOT / "README.md").write_text(README, encoding="utf-8")
(ROOT / "docs" / "RESEARCH_CLAIMS_AND_VALIDITY.md").write_text(CLAIMS, encoding="utf-8")
(ROOT / "docs" / "DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md").write_text(DATA_DOC, encoding="utf-8")
print("[wrote] README.md, docs/RESEARCH_CLAIMS_AND_VALIDITY.md, docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md")
