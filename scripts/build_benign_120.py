"""
scripts/build_benign_120.py
===========================
Extracts Tier-C real benign host windows from artifacts/corpus/events.jsonl.gz
(built from real OTRF/Security-Datasets and Splunk Attack Data background events,
zero hardcoded templates) and writes artifacts/external/benign_sequences_real_120.csv.
"""

import json
import gzip
from pathlib import Path
import pandas as pd

CORPUS_EV = Path("artifacts/corpus/events.jsonl.gz")
OUT_CSV = Path("artifacts/external/benign_sequences_real_120.csv")
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)


def main():
    if not CORPUS_EV.exists():
        raise FileNotFoundError(f"{CORPUS_EV} not found. Run scripts/build_incident_corpus.py first.")
    rows = []
    with gzip.open(CORPUS_EV, "rt", encoding="utf-8") as gz:
        for line in gz:
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("tier") == "Tier-C":
                rows.append({
                    "sequence_id": ev["window_id"],
                    "event_id": ev.get("event_id") or f"EV-{ev.get('event_idx', 0)}",
                    "timestamp": ev["timestamp"],
                    "raw_text": ev["raw_text"],
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"[+] Exported {len(df)} real Tier-C benign events across {df['sequence_id'].nunique()} windows to {OUT_CSV}")


if __name__ == "__main__":
    main()
