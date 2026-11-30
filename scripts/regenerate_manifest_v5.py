"""
scripts/regenerate_manifest_v5.py
=================================
Regenerate artifacts/manifest_v5.json as the VERY LAST build step: recompute
the artifact_sha256 map for every file under artifacts/ (excluding the
manifest itself) using the repository convention -- LF-normalised SHA-256 for
text files (.csv/.tex/.json/.md/.txt), raw SHA-256 otherwise -- and refresh
created_utc. All other manifest keys are preserved.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
TEXT_EXTS = {".csv", ".tex", ".json", ".md", ".txt"}


def sha256_lf(path):
    data = path.read_bytes()
    if path.suffix.lower() in TEXT_EXTS:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main():
    manifest_path = ART / "manifest_v5.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = {}
    for fp in sorted(ART.rglob("*")):
        if fp.is_file() and fp.name != "manifest_v5.json":
            hashes[str(fp.relative_to(ART))] = sha256_lf(fp)
    manifest["artifact_sha256"] = hashes
    manifest["created_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest_v5.json regenerated: {len(hashes)} artifact hashes")


if __name__ == "__main__":
    main()
