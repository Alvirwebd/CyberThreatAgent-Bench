# Research Claims and Validity

## Escalate or Decide: Measuring Where Local ATT&CK Mapping Fails on Real Incident Telemetry, and What False-Escalation- and Cost-Bounded Routing Actually Buys an Analyst.

CyberThreatAgent-Bench is organised around a single main line of **4 core stages** — Raw Events → Parse/Normalise → ATT&CK Technique Mapping → Attack-Chain Graph → Mitigation Ranking — evaluated on 715 real incident windows (13,515 events, 171 campaigns) from OTRF-Security-Datasets (MIT) and Splunk-Attack-Data (Apache-2.0), with SigmaHQ rules (DRL 1.1) and MITRE TRAM (Apache-2.0) used only as reference / instrument-validation corpora.

## Claim C1 — Domain-Shift Collapse

Local mappers trained and validated on Sigma rule prose reach 38.9% Top-1 Exact in-domain (Hierarchical Hybrid, 5 seeds, N = 2,530), degrade to 19.5% on TRAM CTI prose (N = 1,500), and fall to near closed-support chance on raw endpoint runtime telemetry (OTRF Tier-B 7.2%, Splunk Tier-B 6.0% Top-1 Any-Tag), where the unsupervised ZeroShotMapper (6.0% / 5.1%) matches the Hierarchical Hybrid within overlapping campaign-clustered CIs. Interpretation: supervised local mapping substantially overfits rule prose; in-domain Sigma scores must not be read as telemetry performance. Evidence: `artifacts/domain_shift_t3.csv`, Table T3, Figure F3.

## Claim C3 — Routing Is an Operational Cost/Fatigue Result, Not an Accuracy Result

On the n = 200 held-out alert study, confidence routing is statistically indistinguishable from the standalone LLM on single-alert accuracy (paired McNemar p = 0.43); **we do not claim accuracy superiority for routing**. What bounded routing buys, on the N = 240 held-out real-telemetry eval, is false-escalation suppression at fixed budget: benign FER falls from 89.2% (open-source SIEM) and 79.2%–91.7% (unconstrained Plan-and-Execute / ReAct agents) to 15.8%–17.5% under the bounded cascades (Holm-adjusted paired p ≤ 2.06e-04 vs. SIEM), a 5.1x–5.6x reduction in benign analyst pages, at 508–523 mean tokens/window versus 2,328–8,111 for unconstrained agents. The Stage-8 gate uses only window-size-invariant features (`ctab/risk.py`: `FORBIDDEN_WINDOW_SIZE_KEYS` guard) selected on the campaign-disjoint `calib` split (θ8* = 0.575). Evidence: `artifacts/real_grid_summary_t6.csv`, `artifacts/real_routing_frontier_t5.csv`, Tables T5–T7, Figures F4–F6.

## Claim C2 — Error Elasticity on Real Windows

On N = 520 real windows (149 campaigns): Stage-2 Base64/CLI normalisation recovery is an honest null (oracle Δ = 0.0 on Fold-0 Top-1 / Stage-3 Tech F1; RR_2→3 = 1.0035). Downstream, attack-graph edge reconstruction amplifies Stage-3 errors super-linearly (η_3→7 = 1.1511 [1.0646, 1.2398]; Tier-A 1.1943), while strict STIX M1xxx mitigation ranking structurally buffers them (η_3→9 = 0.7588 [0.6338, 0.8535]; Tier-A 0.4870). Evidence: `artifacts/real_error_propagation_t4.csv`, Table T4.

## Threats to Validity (summary)

Full statements in `docs/DATA_AVAILABILITY_ETHICS_AND_VALIDITY.md`. Headlines: (i) OTRF/Splunk captures come from adversary-emulation ranges, not multi-thousand-host production enterprises (external validity); (ii) all Tier-C benign windows — including all 120 eval benign windows — originate from Splunk-Attack-Data background host captures (construct validity of the benign class); (iii) ground truth derives from authoritative execution harnesses plus the 715-window SigmaHQ/ESCU SIEM benchmark, not from a live human Tier-1 analyst timing trial (construct validity of the analyst-cost framing); (iv) TRAM bootstrap rows carry no per-row CIs in the source evaluation and are reported without them (internal validity / reporting).

## Appendices

Appendix A (48-incident synthetic pilot, `artifacts/appendix_pilot/`) and Appendix B (5-seed N = 2,530 Sigma instrument validation, `artifacts/scorecard_aggregated.csv`) are supporting evidence only; no headline claim rests on them.
