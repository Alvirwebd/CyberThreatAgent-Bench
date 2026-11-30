# Cover Letter

To the Editor-in-Chief
*Computers & Security*
Elsevier

Dear Editor-in-Chief,

I submit the manuscript **"Escalate or Decide: Measuring Where Local ATT&CK Mapping Fails on Real Incident Telemetry, and What False-Escalation- and Cost-Bounded Routing Buys an Analyst"** for consideration as a research article in *Computers & Security*.

The paper is a measurement study of automated MITRE ATT&CK triage under realistic input conditions. Its three contributions are:

1. **A leakage-audited real-telemetry corpus and a domain-shift measurement.** We segment 715 incident windows (13,515 events) from the public OTRF and Splunk adversary-emulation captures, audit the corpus with three formal leakage probes, and show that local ATT&CK mappers that reach 38.9% Top-1 accuracy on held-out Sigma rules fall to 6.0%–7.2% on single-technique runtime windows, with the mapper ranking inverting between domains.
2. **An error-propagation measurement.** By oracle ablation on 520 real windows, we show that attack-graph reconstruction amplifies Stage-3 mapping errors (elasticity 1.1511) while strict STIX M1xxx mitigation ranking buffers them (0.7588), and that Stage-2 normalization recovery is a measured null (Δ = 0.0).
3. **A matched-budget routing evaluation with a negative accuracy result, reported as such.** Bounded routing does not improve single-alert accuracy over standalone routing (p = 0.4292, n = 200), and the manuscript makes no accuracy-superiority claim. What it buys is operational: a 5.1x–5.6x reduction in benign false escalations relative to an open-source SIEM baseline (89.2% benign false-escalation rate) and unconstrained LLM agents (79.2%–91.7%), down to 15.8%–17.5%, at roughly 510 tokens per window, across 1,600 real-telemetry architecture × backbone runs.

The work fits the journal's scope in security measurement and security operations: it evaluates deployed-style detection and triage components on real telemetry, states its threats to validity explicitly (including that all benign evaluation windows originate from Splunk background host captures and that no live analyst timing trial was run), and releases the full artifact — code, windowed corpus, canonical result files, and a deterministic cache that reproduces every table and figure with zero API calls.

All results are computed from the frozen artifacts in the accompanying public repository (https://github.com/Alvirwebd/CyberThreatAgent-Bench); the manuscript's tables are generated programmatically from those files so that prose and tables cannot drift.

This manuscript is original, has not been published previously, and is not under consideration by any other journal. The author has approved the manuscript and agrees with its submission to *Computers & Security*. There are no competing interests to declare. A declaration of generative AI and AI-assisted technologies in the writing process is included in the manuscript, as required.

Sincerely,

Alvir Shahriar
Author, on behalf of the work reported in the manuscript
