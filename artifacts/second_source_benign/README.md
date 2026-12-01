# Second Benign Source — Nextron evtx-baseline (supplementary)

A second, independent benign (Tier-C) source for CyberThreatAgent-Bench,
built **only** as a robustness check on the benign false-escalation rate
(FER). It is a supplementary artifact set: it is **not** part of the
published 715-window corpus, no published table or number uses it, and the
published corpus files under `artifacts/corpus/` are untouched.

## Provenance

- **Source:** Nextron Systems, `evtx-baseline` — https://github.com/NextronSystems/evtx-baseline
  (release `v0.8.5`, downloaded 2026-12-01). The same good-log
  baseline SigmaHQ's own CI uses to check rules for false positives.
- **License:** Apache-2.0 (repository LICENSE).
- **Content:** full `winevt\Logs` exports from clean Windows installs with
  Sysmon installed and a full audit policy, after documented goodware
  activity (sample software installation and basic user interaction).
- **Archives used** (in `~/workspace/nextron_evtx/`, outside this repo):

| Baseline machine | Archive | Bytes | SHA-256 (first 16) |
| :--- | :--- | ---: | :--- |
| win10-client | `win10-client.tgz` | 70,844,052 | `d48f1b328d48db6c…` |
| win11-client | `win11-client.tgz` | 133,144,670 | `6caab8391ac3cf71…` |
| win2022-ad | `win2022-ad.tgz` | 65,991,035 | `dde89557c8dd1975…` |
| win2022-evtx | `win2022-evtx.tgz` | 27,433,731 | `29406757f9761b56…` |
| win7-x86 | `win7-x86.tgz` | 11,109,250 | `e755f3cd48f8a3dc…` |

## Construction (scripts/build_second_source_benign.py)

- EVTX records are decoded with `evtx_dump` v0.15.1 (Rust EVTX parser) and
  rendered by the main corpus builder's own `parse_xml_winevent()`
  (`scripts/build_incident_corpus.py`), so `raw_text` is the same flattened
  pipe-separated `key=value` format as the published corpus; events are kept
  under the builder's acceptance rule (rendered text ≥ 80 chars, parsed
  timestamp).
- Channels parsed per machine: `Security`, `System`, and
  `Microsoft-Windows-Sysmon/Operational` — the channels that carry the
  security-relevant EventIDs the Tier-C definition uses, and exactly the
  channel mix of the published Tier-C.
- Segmentation and Tier-C selection reuse the builder's functions and rules
  verbatim: per-capture segmentation by (host, user) with a >15-minute gap
  boundary and a 35-event segment cap (`segment_events_leak_free`); a
  segment qualifies only if **every** event passes `is_benign_event()` (the
  corpus benign filter — this is also the attack-artefact sanity gate: any
  window containing an attack-tool artefact is excluded by construction)
  and it carries at least one security-relevant EventID
  (`has_sec_relevant_noise`); qualifying segments are chopped into
  ≤6-event windows (the builder's step-6 chop), each of which must again
  carry a security-relevant event. The builder's 2-minute attack-boundary
  guard is not applicable: this source contains no attack windows.
- Selection mirrors the builder's `add_windows()`: Sigma-training-text
  SHA-256 event dedup, window-signature dedup, first-come order, capped at
  18 windows per baseline machine and 90 in total.
- Host IDs are anonymised as `HOST-NX####`; window IDs are
  `Tier-C-NX-####`; `campaign_id` is the baseline machine name;
  `corpus` = `Nextron-EVTX-Baseline`; `split` = `eval` (supplementary —
  these files are the only place this split membership exists).

## Yield

| Machine | Windows |
| :--- | ---: |
| win10-client | 18 |
| win11-client | 18 |
| win2022-ad | 18 |
| win2022-evtx | 18 |
| win7-x86 | 18 |

Total: **90 windows / 498 events** across
5 baseline machines.

| Machine | Channel file | Events parsed | Candidate windows | Selected |
| :--- | :--- | ---: | ---: | ---: |
| win10-client | Security.evtx | 3,415 | 19 | 5 |
| win10-client | System.evtx | 759 | 0 | 0 |
| win10-client | Microsoft-Windows-Sysmon%4Operational.evtx | 746,110 | 86,620 | 13 |
| win11-client | Security.evtx | 4,916 | 0 | 0 |
| win11-client | System.evtx | 392 | 0 | 0 |
| win11-client | Microsoft-Windows-Sysmon%4Operational.evtx | 1,722,937 | 233,146 | 18 |
| win2022-ad | Security.evtx | 4,138 | 0 | 0 |
| win2022-ad | System.evtx | 587 | 0 | 0 |
| win2022-ad | Microsoft-Windows-Sysmon%4Operational.evtx | 428,757 | 34,508 | 18 |
| win2022-evtx | Security.evtx | 22,063 | 0 | 0 |
| win2022-evtx | System.evtx | 1,084 | 2 | 2 |
| win2022-evtx | Microsoft-Windows-Sysmon%4Operational.evtx | 171,016 | 15,919 | 16 |
| win7-x86 | Security.evtx | 924 | 7 | 4 |
| win7-x86 | System.evtx | 481 | 0 | 0 |
| win7-x86 | Microsoft-Windows-Sysmon%4Operational.evtx | 126,032 | 7,470 | 14 |

Selected-window channel mix (events):

| Channel | Events |
| :--- | ---: |
| Microsoft-Windows-Sysmon/Operational | 461 |
| Security | 30 |
| System | 7 |

## Honest caveat

These baselines are **scripted goodware activity on fresh installs**
(OS installation, sample software installation, basic user interaction on
otherwise idle machines), not real-employee traffic and not a sample of
enterprise benign diversity. The source is clean by design and every window
additionally passed the corpus benign filter, but the activity is
installation-heavy and Sysmon-registry-heavy compared with the Splunk
Attack Data background captures behind the published Tier-C. FER measured
here is a second measurement on a different scripted background — a
robustness check on the gate's false-escalation behaviour, not a
replacement for the published Tier-C and not production evidence.

## Scoring

`scripts/score_second_source_benign.py` scores the two no-LLM arms (the
2,375-rule SigmaHQ SIEM baseline and the Local-Only gated waterfall) on
these windows and on the published Splunk Tier-C eval windows as a control;
results in `fer_results.csv` next to this file.
