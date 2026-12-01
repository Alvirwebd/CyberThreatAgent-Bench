# Data Availability, Ethics, and Validity

## Escalate or Decide: Measuring Where Local ATT&CK Mapping Fails on Real Incident Telemetry, and What False-Escalation- and Cost-Bounded Gating Actually Buys an Analyst.

## 1. Per-Corpus License Audit

| Corpus | Role in this study | License |
| :--- | :--- | :--- |
| OTRF/Security-Datasets | Real telemetry: 148 windows | MIT |
| splunk/attack_data | Real telemetry: 567 windows (incl. all Tier-C benign) | Apache-2.0 |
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
- Tier-C benign windows come from Splunk host background sessions — real benign activity, but from emulation-range hosts, and all 120 eval benign windows are Splunk-sourced; benign FER is therefore a Splunk-background measurement, stated transparently in Table T7 and Figure F6.
- **Second benign source (robustness check):** 90 benign windows built from Nextron Systems' `evtx-baseline` (release v0.8.5, Apache-2.0; clean Windows installs with Sysmon and a full audit policy — the good-log baseline used by SigmaHQ's own CI), constructed with the same Tier-C segmentation and benign-filter rules and kept as a separate supplementary artifact set (`artifacts/second_source_benign/`); the published corpus is unchanged. Scoring the two no-LLM arms with the published gate unrefitted — the same code path reproduces the published Splunk Tier-C eval FERs exactly (SIEM 89.2%, Local-Only 16.7%) — gives SIEM FER = 96.7% (87/90) and gated Local-Only FER = 48.9% (44/90) on the second source. The arm ordering replicates and the gate still roughly halves false escalations, but the absolute gated FER does not transfer across backgrounds (per-machine gated FER 22.2%–94.4%), so the headline FER remains a Splunk-background measurement and gate calibration should be refitted per background. The Nextron activity is scripted install-time goodware on fresh installs, not real-employee traffic.
- "Analyst pages" are operationalised as escalated benign windows; no live human Tier-1 analyst timing trial was run. Ground truth comes from authoritative execution harnesses plus the 2,375-rule SigmaHQ/ESCU SIEM benchmark.
- **ATT&CK version pinning:** the benchmark pins ATT&CK Enterprise 16.1 as its reference version — the bundled 16.1 STIX snapshot defines the mappers' label space, the closed-support chance floors, and the STIX M1xxx mitigation gold. Upstream Splunk ESCU / Attack Data annotations track the then-current ATT&CK release, so 13 Splunk windows carry gold technique IDs that postdate the pin: T1685 or T1685.001 in nine windows (T1685 was created in ATT&CK v19 by merging T1562.001, Disable or Modify Tools, under the Defense Impairment tactic), T1688 in two, and T1673 and T1176.001 in one each. Four are Splunk Tier-B windows whose sole gold technique is outside the 16.1 label space and unreachable for every mapper; they are scored as misses for all five mappers, exactly as published, so no reported score changes under the pin (ceiling effect ≤1.3 points on the Splunk Tier-B domain, shared equally by all arms). Labels are disclosed, not rewritten, to preserve provenance.
- **Author spot-check of labels (post-hoc, n = 30):** the author independently re-inspected a stratified random sample of 30 eval windows (seed 20261201; 12 Tier-A, 8 Tier-B, 10 Tier-C) against their dataset labels. 10 labels were confirmed consistent with the window's visible events, 5 were judged inconsistent, and 15 were undecidable from the window alone (most often truncated event fields, or technique evidence plausibly outside the sampled window); agreement on the decidable subset was 66.7% (10/15). Disagreements concentrated in Tier-A technique labels (3 of 12 judged inconsistent); no Tier-C benign window was judged mislabelled at window level (5 confirmed, 5 undecidable), which bounds — but does not eliminate — label noise in the FER measurements. This is reported as a limitation, not as human verification of the corpus. Full judgements: `artifacts/spotcheck/author_spotcheck_answers.json`. An incident-level re-check of the 20 windows judged inconsistent or undecidable, against the full event set of each window's host incident (`artifacts/spotcheck/incident_level_check.csv`), supports 5 of them from evidence elsewhere in the same host incident (window-truncation artefacts, including 2 of the 5 judged inconsistent), leaves 5 unsupported even at incident level (label-error candidates), and leaves 10 undecidable. Two of the five undecidable Tier-C windows sit in host incidents whose full event sets show password-spraying patterns (bursts of failed logons across many usernames, drawn from a brute-force capture), suggesting that some attack traffic may be labelled benign; that would make the reported FER conservative (overstated) rather than understated, but it qualifies the claim that benign labels are noise-free. The sample also contains the technique label T1685, which has no entry in the ATT&CK 16.1 snapshot bundled with the benchmark — an upstream annotation against a newer ATT&CK release (see the version-pinning note above). A second, non-author annotator then judged a blinded sample of 100 eval windows (seed 20261202; 40 Tier-A, 27 Tier-B, 33 Tier-C, including the author's 30, shuffled and unmarked), seeing only the events — no labels, tiers, or sources. The annotator abstained on 42 of 100, close to the author's own undecidable rate (15/30), indicating many windows lack enough visible evidence to decide at window level. On the 58 decided windows, binary (attack vs normal) agreement with the dataset labels was 70.7% (41/58), Cohen's kappa = 0.43; on the 23 windows where annotator and dataset both judged attack, technique identification reached 36.5% recall and 60.5% precision against the dataset technique lists. This is convergent evidence about window-level verifiability, not validation of the labels. Full judgements: `artifacts/spotcheck/annotator_b_answers.json`.

### Internal validity
- Splits are campaign-disjoint (0 shared `campaign_id` between `calib` and `eval`); a ≥120 s within-capture attack-to-benign quiet-gap guard (observed minimum 141.9 s) and 0 duplicate SHA-256 event hashes vs. the Sigma training corpus bound leakage (Probe 3).
- Lexical overlap between gold technique names and Sigma rule text is measured, not assumed away (Probe 1 = 0.4437).
- The Stage-8 escalation gate is forbidden from using window-size features (`FORBIDDEN_WINDOW_SIZE_KEYS` in `ctab/risk.py`, enforced by `assert_no_window_size_confounds`), and the benign window-length quartile check (Figure F6a) confirms the routing result is not a window-size artefact.

### External validity
- OTRF/Splunk captures originate from adversary-emulation ranges rather than multi-thousand-host production enterprises; absolute FER/recall levels should be expected to shift in production SOCs, even though the *relative* ordering (bounded routing vs. unconstrained escalation) is the claim.
- Backbones are pinned hosted models (Gemini 3.5 Flash-Lite, Qwen 3.8 27B via Groq); results are replayed from cache and may not transfer to future model revisions.

## 4. Reproducibility Appendix & Cache Ledger

- **Cache ledger:** `artifacts/cache_key_manifest.json` lists every cached LLM call behind the real-telemetry grid: 3145 entries across 7 files under `ctab_bench/cache/real_grid/`, each with its SHA-256 prompt key (`cache_key`), the SHA-256 of the exact prompt text, and the SHA-256 of its cache file.
- **1-command reproduction (0 API tokens):**
  ```bash
  python scripts/build_cs_publication_suite.py && python scripts/build_cs_figures.py && python scripts/build_cs_docs.py && pytest tests/test_benchmark_contracts.py -v
  ```
  All tables, figures, and this documentation regenerate deterministically from the frozen CSVs and the deterministic cache replay; no network or API key is required.
- **Artifact integrity:** `artifacts/manifest_v5.json` records LF-normalised SHA-256 digests for the artifact tree and is verified by the contract test suite.
- **Frozen deposit (DOI):** Shahriar, A. (2026). CyberThreatAgent-Bench: Real-Telemetry Evaluation Artifacts for 'Escalate or Decide' (Computers & Security submission) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24706186 — the frozen snapshot of this artifact tree; the GitHub repository remains the living version.
