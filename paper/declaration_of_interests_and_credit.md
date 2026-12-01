# Declarations — Computers & Security Submission

Manuscript: **Escalate or Decide: Measuring Where Local ATT&CK Mapping Fails on Real Incident Telemetry, and What False-Escalation- and Cost-Bounded Routing Buys an Analyst**

## CRediT authorship contribution statement

**Alvir Shahriar:** Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, Data curation, Writing – original draft, Writing – review and editing, Visualization.

## Declaration of competing interests

The author declares that there are no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data and code availability statement

All code, the windowed evaluation corpus, the canonical result CSVs, the generated LaTeX tables and figures, and the deterministic LLM cache ledger are publicly available at https://github.com/Alvirwebd/CyberThreatAgent-Bench. A frozen snapshot of the evaluation artifacts is deposited with Zenodo: Shahriar, A. (2026). CyberThreatAgent-Bench: Real-Telemetry Evaluation Artifacts for 'Escalate or Decide' (Computers & Security submission) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.24706186 Every table and figure in the manuscript regenerates from the frozen CSVs and the cached model outputs with zero API calls; `artifacts/manifest_v5.json` records LF-normalized SHA-256 digests of the artifact tree, and the contract test suite (`tests/test_benchmark_contracts.py`) verifies the numerical reconciliation between the CSVs, the tables, the README, and this manuscript.

Upstream data remain under their original licenses: OTRF Security Datasets (MIT), Splunk Attack Data and Splunk Security Content (Apache-2.0), SigmaHQ rules (Detection Rule License 1.1), MITRE TRAM and ATT&CK STIX 16.1 (Apache-2.0 / MITRE Terms of Use). Derived artifacts are redistributed only as windowed evaluation data consistent with those licenses.

## Ethics statement

All telemetry derives from lab and adversary-emulation ranges published openly by their maintainers. No production enterprise telemetry was collected, no human subjects were involved, and the released artifacts contain no real personally identifiable information: hostnames and usernames are anonymized tokens and network addresses are range-internal.

## Declaration of generative AI and AI-assisted technologies in the writing process

During the preparation of this work the author used AI-assisted tools for drafting support, language editing, and code assistance in the preparation of the analysis scripts and manuscript text. After using these tools, the author reviewed and edited the content as needed and takes full responsibility for the content of the publication. No AI tool is listed as an author, and no AI tool was used to generate or alter experimental data: all reported results are computed from the frozen evaluation artifacts described above.
