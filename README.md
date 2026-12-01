# CyberThreatAgent-Bench

## Escalate or Decide: Measuring Where Local ATT&CK Mapping Fails on Real Incident Telemetry, and What False-Escalation- and Cost-Bounded Routing Actually Buys an Analyst.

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

Local ATT&CK mappers that look strong on Sigma rule prose (38.9% Top-1 Exact, 5 seeds, N = 2,530) collapse on real incident telemetry: 19.5% on MITRE TRAM CTI prose and near closed-support chance on raw OTRF / Splunk endpoint runtime windows, where an unsupervised ZeroShot mapper matches the supervised Hierarchical Hybrid within overlapping campaign-clustered CIs — the signature of rule-prose overfitting (Claim C1). Routing those mappers to an LLM is **not** accuracy-superior (paired McNemar p = 0.43, n = 200), and we do not claim otherwise; what false-escalation- and cost-bounded routing actually buys an analyst is a 5.1x–5.6x reduction in benign false escalations — from 89.2% (open-source SIEM) and 79.2%–91.7% (unconstrained LLM agents) down to 15.8%–17.5% — at roughly 508 tokens/window instead of 2,328–8,111 (Claim C3). On real windows, Stage-2 normalisation errors do not measurably cause Stage-3 failures (oracle Δ = 0.0), but Stage-3 errors are amplified super-linearly by attack-graph reconstruction (η_3→7 = 1.1511 [1.0646, 1.2398]) and buffered by strict STIX M1xxx mitigation ranking (η_3→9 = 0.7588 [0.6338, 0.8535]) (Claim C2, N = 520).

---

## Corpus Datasheet (Table T1)

715 real incident windows / 13,515 events / 171 campaigns, segmented strictly by (host, user, timestamp) with a ≤15 min window boundary and a ≥120 s within-capture attack-to-benign quiet-gap guard, split campaign-disjointly into `calib` / `eval` (0 shared campaigns). Full table: [`artifacts/latex/table_t1_corpus_datasheet.tex`](artifacts/latex/table_t1_corpus_datasheet.tex).

| Corpus | License | Windows | Tier-A | Tier-B | Tier-C |
| :--- | :--- | ---: | ---: | ---: | ---: |
| OTRF-Security-Datasets | MIT | 148 | 65 | 83 | 0 |
| Splunk-Attack-Data | Apache-2.0 | 567 | 90 | 317 | 160 |

Leakage probes (`artifacts/corpus/leakage_probes.json`): Probe 1 lexical overlap = 0.4437 (masking gold technique names drops Top-1 by 0.12); Probe 2 split hygiene = 0 shared campaigns, minimum within-capture attack-to-benign gap 141.9 s; Probe 3 train contamination = 0 duplicate SHA-256 event hashes vs. the Sigma training corpus.

## Domain Shift (Table T3, Claim C1)

| Mapper | Sigma (N=2,530) | TRAM (N=1,500) | OTRF Tier-B | Splunk Tier-B |
| :--- | ---: | ---: | ---: | ---: |
| Hierarchical Hybrid | 0.389 | 0.195 | 0.072 | 0.060 |
| ZeroShot (unsupervised) | 0.246 | 0.181 | 0.060 | 0.051 |

Full table with chance floors, lifts and CIs: [`artifacts/latex/table_t3_domain_shift.tex`](artifacts/latex/table_t3_domain_shift.tex); figure: `artifacts/figures/fig_f3_domain_shift_with_chance_floors.png`.

## Architecture × Backbone Grid (Table T6, Claim C3)

Held-out `eval`, N = 240 windows (120 Tier-A malicious + 120 Tier-C benign), plus N = 80 robustness subsample arms. Full table with campaign-clustered CIs and paired McNemar + Holm–Bonferroni p-values: [`artifacts/latex/table_t6_architecture_grid.tex`](artifacts/latex/table_t6_architecture_grid.tex).

| Arm | N | Recall | Benign FER | Tech F1 | Mit nDCG@3 | Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Open-Source SIEM (SigmaHQ 2,375) | 240 | 0.808 | 0.892 | 0.086 | 0.216 | 0 |
| Local-Only 4-Stage | 240 | 0.558 | 0.167 | 0.081 | 0.422 | 0 |
| Confidence Cascade × Gemini | 240 | 0.492 | 0.175 | 0.110 | 0.444 | 508 |
| Confidence Cascade × Qwen | 240 | 0.500 | 0.158 | 0.108 | 0.432 | 523 |
| Plan-and-Execute × Gemini | 240 | 0.842 | 0.792 | 0.093 | 0.517 | 2,328 |
| Autonomous ReAct T=6 × Gemini | 240 | 0.900 | 0.917 | 0.108 | 0.447 | 4,991 |
| ReAct T=6 × Qwen (robustness subsample) | 80 | 0.675 | 0.800 | 0.074 | 0.275 | 8,111 |
| ReAct T=12 × Gemini (robustness subsample) | 80 | 0.925 | 0.875 | 0.098 | 0.373 | 5,052 |

## Matched-Budget Routing Frontier (Table T5)

Per-Stage Gate vs. Single Global Threshold over the Stage-8 invariant gate θ8 ∈ [0.25, 0.75]. The `calib`-selected operating point is θ8* = 0.575 (escalation 36.25%, recall 0.558, benign FER 0.167, 487.4 tokens); θ8 = 0.45 is the high-recall point. Full table: [`artifacts/latex/table_t5_routing_frontier.tex`](artifacts/latex/table_t5_routing_frontier.tex); spine figure: `artifacts/figures/fig_f4_benign_fer_vs_escalation_budget.png`.

## SIEM Comparison (Table T7)

Head-to-head of Open-Source SIEM (SigmaHQ + ESCU), the Per-Stage Bounded Cascade, and Autonomous ReAct (T=6) on held-out eval, per-corpus Tier-A subsets (OTRF N = 41, Splunk N = 79), and the full corpus for the SIEM baseline (N = 715: recall 0.708, benign FER 0.900). Full table: [`artifacts/latex/table_t7_siem_comparison.tex`](artifacts/latex/table_t7_siem_comparison.tex).

## Real Error Elasticity (Table T4, Claim C2)

On N = 520 real windows (149 campaigns): oracle Stage-2 recovery Δ = 0.0 on Stage-3 Tech F1 and Δ = 0.0 on Stage-9 mitigation (honest nulls); conditional risk ratio RR_2→3 = 1.0035; graph elasticity η_3→7 = 1.1511 [1.0646, 1.2398] (Tier-A 1.1943) amplifies Stage-3 error; mitigation elasticity η_3→9 = 0.7588 [0.6338, 0.8535] (Tier-A 0.4870) buffers it. Full table: [`artifacts/latex/table_t4_error_propagation.tex`](artifacts/latex/table_t4_error_propagation.tex).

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

Every LLM response behind the real-telemetry grid is replayable from the SHA-256 prompt-key cache (3145 entries, `ctab_bench/cache/real_grid/*.jsonl`, ledger in `artifacts/cache_key_manifest.json`), so the full publication suite reproduces deterministically with **0 API tokens**. `artifacts/manifest_v5.json` records LF-normalised SHA-256 digests of all artifacts.

## Data Availability, Ethics & Validity

See [`docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md`](docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md) for the per-corpus license audit (OTRF MIT; Splunk Apache-2.0; MITRE TRAM / ATT&CK STIX 16.1 Apache-2.0 / MITRE Terms; SigmaHQ DRL 1.1), the telemetry sanitisation procedure (lab/emulation provenance, hostname/username anonymisation, 0 real PII), threats to construct / internal / external validity, and the reproducibility cache ledger. Claims and validity discussion: [`docs/RESEARCH_CLAIMS_AND_VALIDITY.md`](docs/RESEARCH_CLAIMS_AND_VALIDITY.md).

**Frozen deposit:** Shahriar, A. (2026). CyberThreatAgent-Bench: Real-Telemetry Evaluation Artifacts for 'Escalate or Decide' (Computers & Security submission) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24706186 — the frozen snapshot of this repository's evaluation artifacts; this GitHub repository remains the living version.

## Citation

```bibtex
@misc{shahriar2026cyberthreatagentbench,
  author       = {Shahriar, Alvir},
  title        = {CyberThreatAgent-Bench: A Multi-Stage Benchmark for Autonomous Threat Detection and ATT&CK Mapping Agents},
  year         = {2026},
  howpublished = {\url{https://github.com/Alvirwebd/CyberThreatAgent-Bench}},
  note         = {Open-source research benchmark and reproducibility repository}
}
```

## License & Attribution

- **Source Code & Benchmark Architecture:** Released under the [Apache 2.0 License](LICENSE).
- **Upstream SigmaHQ Rules:** authored by the [SigmaHQ Community](https://github.com/SigmaHQ/sigma), licensed under the [Detection Rule License (DRL 1.1)](https://github.com/SigmaHQ/sigma/blob/master/LICENSE.Detection.Rules.md).
- **MITRE ATT&CK®:** MITRE ATT&CK is a registered trademark of The MITRE Corporation.
