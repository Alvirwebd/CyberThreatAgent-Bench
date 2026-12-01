"""
scripts/build_second_source_benign.py
=====================================
Build a SECOND, independent benign (Tier-C) source for CyberThreatAgent-Bench
from Nextron Systems' evtx-baseline (Apache-2.0) -- full winevt Logs exports
from clean Windows installs with Sysmon + full audit policy and documented
goodware activity (the good-log baseline used by SigmaHQ's own CI).

This is a SUPPLEMENTARY artifact set under artifacts/second_source_benign/.
The published corpus (artifacts/corpus/, 715 windows) and every published
number stay frozen: nothing here reads or writes artifacts/corpus/.

Construction reuses the main corpus builder (scripts/build_incident_corpus.py)
verbatim where it matters:
  - EVTX records are converted with evtx_dump (Rust EVTX parser, v0.15.1) and
    rendered by the builder's own parse_xml_winevent(), so raw_text is the
    same flattened pipe-separated key=value format as the published corpus.
    Events are kept under the same acceptance rule as the builder's
    parse_raw_lines_to_events(): raw_text >= 80 chars and a parsed timestamp.
  - Windows are segmented with the builder's segment_events_leak_free()
    (per capture = one channel file of one machine; group by (host, user);
    new window on >15 min gap; max 35 events per segment).
  - Tier-C selection is the builder's rule: a segment whose events ALL pass
    is_benign_event() and which has_sec_relevant_noise() is chopped into
    <=6-event sub-windows (the builder's step-6 chop); each sub-window needs
    >= 2 events and its own security-relevant event. The builder's 2-minute
    attack-boundary guard is N/A here: the source contains no attack windows.
  - Selection mirrors the builder's add_windows(): Sigma-training-text
    SHA-256 event dedup, window-signature dedup, first-come order, with a
    per-machine cap of 18 and a total cap of 90 (target 60-100 windows).

Channels parsed per machine: Security, System, and Sysmon Operational --
the three channels that carry the security-relevant EventIDs the Tier-C
definition uses, and exactly the channel mix of the published Tier-C
(Sysmon / Security / System only; all published Tier-C windows are
single-channel, matching the per-capture segmentation here).

Inputs (outside the repo, see artifacts/second_source_benign/README.md):
  $NEXTRON_DIR/extracted/<folder>/*.evtx   (release archives, extracted)
  $NEXTRON_DIR/bin/evtx_dump               (evtx_dump v0.15.1 binary)
with $NEXTRON_DIR defaulting to ~/workspace/nextron_evtx.

Outputs:
  artifacts/second_source_benign/incidents.csv   (published corpus schema)
  artifacts/second_source_benign/events.jsonl.gz (published corpus schema)
  artifacts/second_source_benign/README.md       (provenance + construction)
"""

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.build_incident_corpus import (
    clean_log_text,
    has_sec_relevant_noise,
    is_benign_event,
    parse_xml_winevent,
    segment_events_leak_free,
)
from ctab import get_canonical_benchmark

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "artifacts" / "second_source_benign"

NEXTRON_DIR = Path(os.environ.get("NEXTRON_DIR", Path.home() / "workspace" / "nextron_evtx"))
EXTRACTED = NEXTRON_DIR / "extracted"
EVTX_DUMP = NEXTRON_DIR / "bin" / "evtx_dump"
RELEASE_TAG = "v0.8.5"
RELEASE_URL = "https://github.com/NextronSystems/evtx-baseline"

# (campaign_id / baseline name, extracted folder, release archive file)
MACHINES = [
    ("win10-client", "Logs_Client", "win10-client.tgz"),
    ("win11-client", "Logs_Win11", "win11-client.tgz"),
    ("win2022-ad", "Win2022-AD", "win2022-ad.tgz"),
    ("win2022-evtx", "win2022-evtx", "win2022-evtx.tgz"),
    ("win7-x86", "win7-x86", "win7-x86.tgz"),
]
CHANNEL_FILES = [
    "Security.evtx",
    "System.evtx",
    "Microsoft-Windows-Sysmon%4Operational.evtx",
]
PER_MACHINE_CAP = 18
TOTAL_CAP = 90
MAX_EVENTS_PER_CHANNEL = 2_000_000  # safety valve; reported if triggered

CORPUS_NAME = "Nextron-EVTX-Baseline"
LICENSE_NAME = "Apache-2.0"


def iter_evtx_xml_blocks(evtx_path: Path):
    """Stream evtx_dump XML output, yielding one <Event>...</Event> string per record."""
    proc = subprocess.Popen(
        [str(EVTX_DUMP), "-o", "xml", str(evtx_path)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    block_lines = []
    for line in proc.stdout:
        if re.fullmatch(r"Record \d+", line.strip()):
            if block_lines:
                yield "".join(block_lines)
            block_lines = []
        else:
            block_lines.append(line)
    if block_lines:
        yield "".join(block_lines)
    proc.wait()


def parse_channel(evtx_path: Path):
    """Convert one .evtx channel file to builder-format event dicts."""
    events = []
    truncated = False
    for block in iter_evtx_xml_blocks(evtx_path):
        if "<Event" not in block or "<EventID" not in block:
            continue
        ev = parse_xml_winevent(block)
        # Same acceptance rule as the builder's parse_raw_lines_to_events()
        if ev and len(ev["raw_text"]) >= 80 and ev["timestamp"] is not None:
            events.append(ev)
            if len(events) >= MAX_EVENTS_PER_CHANNEL:
                truncated = True
                break
    return events, truncated


def tier_c_candidates(events, campaign_id):
    """The builder's Tier-C rule: all-benign segments with security-relevant
    noise, chopped into <=6-event sub-windows (builder step-6 chop)."""
    segments = segment_events_leak_free(events, campaign_id, gap_minutes=15, max_events=35)
    cands = []
    for _host, _user, w_evs in segments:
        if all(is_benign_event(e) for e in w_evs) and has_sec_relevant_noise(w_evs):
            for b_off in range(0, len(w_evs), 6):
                sub = w_evs[b_off:b_off + 6]
                if len(sub) >= 2 and has_sec_relevant_noise(sub):
                    cands.append(sub)
    return cands


def main():
    if not EVTX_DUMP.exists():
        sys.exit(f"evtx_dump binary not found at {EVTX_DUMP}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    bench_df = get_canonical_benchmark()
    sigma_hashes = {
        hashlib.sha256(clean_log_text(t).encode("utf-8")).hexdigest()
        for t in bench_df["text"].astype(str)
    }

    host_ids = {}  # xml host -> HOST-NX####
    def anon_host(xml_host):
        if xml_host not in host_ids:
            host_ids[xml_host] = f"HOST-NX{len(host_ids) + 1:04d}"
        return host_ids[xml_host]

    seen_win_hashes = set()
    rows, ev_rows = [], []
    stats = []  # (machine, channel, n_events, n_candidates, n_selected, truncated)
    per_machine_selected = {}

    for machine, folder, _archive in MACHINES:
        machine_selected = 0
        for chan_file in CHANNEL_FILES:
            evtx_path = EXTRACTED / folder / chan_file
            if not evtx_path.exists():
                print(f"[!] {machine}: missing {chan_file}, skipped")
                continue
            events, truncated = parse_channel(evtx_path)
            cands = tier_c_candidates(events, machine)
            n_selected_here = 0
            for w_evs in cands:
                if machine_selected >= PER_MACHINE_CAP or len(rows) >= TOTAL_CAP:
                    break
                # Builder's add_windows() Sigma-text event dedup
                dedup_evs = [
                    e for e in w_evs
                    if hashlib.sha256(e["raw_text"].encode("utf-8")).hexdigest() not in sigma_hashes
                ]
                if not dedup_evs:
                    continue
                xml_host = w_evs[0]["host"]
                win_sig = hashlib.sha256(
                    ("Tier-C|" + xml_host + "|" + "|".join(e["raw_text"] for e in dedup_evs)).encode("utf-8")
                ).hexdigest()
                if win_sig in seen_win_hashes:
                    continue
                seen_win_hashes.add(win_sig)
                wid = f"Tier-C-NX-{len(rows):04d}"
                rows.append({
                    "window_id": wid,
                    "tier": "Tier-C",
                    "corpus": CORPUS_NAME,
                    "license": LICENSE_NAME,
                    "campaign_id": machine,
                    "host": anon_host(xml_host),
                    "os": dedup_evs[0]["os"],
                    "t_start": dedup_evs[0]["timestamp"].isoformat(),
                    "t_end": dedup_evs[-1]["timestamp"].isoformat(),
                    "n_events": len(dedup_evs),
                    "has_sec_relevant_noise": bool(has_sec_relevant_noise(dedup_evs)),
                    "techniques": "[]",
                    "n_techniques": 0,
                    "split": "eval",
                })
                for e_i, e in enumerate(dedup_evs):
                    ev_rows.append({
                        "window_id": wid,
                        "event_idx": e_i,
                        "tier": "Tier-C",
                        "timestamp": e["timestamp"].isoformat(),
                        "event_id": e["event_id"],
                        "raw_text": e["raw_text"],
                    })
                machine_selected += 1
                n_selected_here += 1
            stats.append((machine, chan_file, len(events), len(cands), n_selected_here, truncated))
            print(f"[+] {machine} / {chan_file}: {len(events)} events, "
                  f"{len(cands)} candidates, {n_selected_here} selected"
                  + (" [TRUNCATED]" if truncated else ""))
            if len(rows) >= TOTAL_CAP:
                break
        per_machine_selected[machine] = machine_selected
        print(f"[+] {machine}: {machine_selected} windows selected (cap {PER_MACHINE_CAP})")
        if len(rows) >= TOTAL_CAP:
            break

    # ---- write outputs -------------------------------------------------
    import pandas as pd
    inc_path = OUT_DIR / "incidents.csv"
    pd.DataFrame(rows).to_csv(inc_path, index=False)
    ev_path = OUT_DIR / "events.jsonl.gz"
    with gzip.open(ev_path, "wt", encoding="utf-8") as gz:
        for er in ev_rows:
            gz.write(json.dumps(er) + "\n")

    # ---- provenance for the README -------------------------------------
    archive_rows = []
    for machine, _folder, archive in MACHINES:
        ap = NEXTRON_DIR / archive
        if ap.exists():
            data = ap.read_bytes()
            archive_rows.append(
                f"| {machine} | `{archive}` | {len(data):,} | `{hashlib.sha256(data).hexdigest()[:16]}…` |"
            )
    chan_mix = {}
    for er in ev_rows:
        m = re.search(r"Channel=([^|]+)", er["raw_text"])
        chan = m.group(1).strip() if m else "(none)"
        chan_mix[chan] = chan_mix.get(chan, 0) + 1
    chan_rows = "\n".join(
        f"| {c} | {n} |" for c, n in sorted(chan_mix.items(), key=lambda kv: -kv[1])
    )
    stat_rows = "\n".join(
        f"| {m} | {c} | {ne:,} | {nc:,} | {ns} |" for (m, c, ne, nc, ns, _t) in stats
    )
    machine_rows = "\n".join(
        f"| {m} | {per_machine_selected.get(m, 0)} |" for m, _f, _a in MACHINES
    )

    readme = f"""# Second Benign Source — Nextron evtx-baseline (supplementary)

A second, independent benign (Tier-C) source for CyberThreatAgent-Bench,
built **only** as a robustness check on the benign false-escalation rate
(FER). It is a supplementary artifact set: it is **not** part of the
published 715-window corpus, no published table or number uses it, and the
published corpus files under `artifacts/corpus/` are untouched.

## Provenance

- **Source:** Nextron Systems, `evtx-baseline` — {RELEASE_URL}
  (release `{RELEASE_TAG}`, downloaded 2026-12-01). The same good-log
  baseline SigmaHQ's own CI uses to check rules for false positives.
- **License:** Apache-2.0 (repository LICENSE).
- **Content:** full `winevt\\Logs` exports from clean Windows installs with
  Sysmon installed and a full audit policy, after documented goodware
  activity (sample software installation and basic user interaction).
- **Archives used** (in `~/workspace/nextron_evtx/`, outside this repo):

| Baseline machine | Archive | Bytes | SHA-256 (first 16) |
| :--- | :--- | ---: | :--- |
{chr(10).join(archive_rows)}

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
  {PER_MACHINE_CAP} windows per baseline machine and {TOTAL_CAP} in total.
- Host IDs are anonymised as `HOST-NX####`; window IDs are
  `Tier-C-NX-####`; `campaign_id` is the baseline machine name;
  `corpus` = `Nextron-EVTX-Baseline`; `split` = `eval` (supplementary —
  these files are the only place this split membership exists).

## Yield

| Machine | Windows |
| :--- | ---: |
{machine_rows}

Total: **{len(rows)} windows / {len(ev_rows)} events** across
{len([m for m in per_machine_selected if per_machine_selected[m] > 0])} baseline machines.

| Machine | Channel file | Events parsed | Candidate windows | Selected |
| :--- | :--- | ---: | ---: | ---: |
{stat_rows}

Selected-window channel mix (events):

| Channel | Events |
| :--- | ---: |
{chan_rows}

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
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")

    print("=" * 72)
    print(f"Wrote {inc_path} ({len(rows)} windows)")
    print(f"Wrote {ev_path} ({len(ev_rows)} events)")
    print(f"Wrote {OUT_DIR / 'README.md'}")
    print(f"Per-machine: {per_machine_selected}")


if __name__ == "__main__":
    main()
