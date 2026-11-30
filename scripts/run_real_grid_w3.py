"""
scripts/run_real_grid_w3.py
===========================
Week 3 Real-Telemetry Architecture x Backbone Grid (Steps W3.1 + W3.2):
Evaluates on the locked campaign-disjoint held-out eval set (120 Tier-A + 120 Tier-C = 240 windows)
from artifacts/corpus/incidents.csv and artifacts/corpus/events.jsonl.gz:

  - Baseline 0: Open-Source SIEM (2,375 SigmaHQ YAML rules) [CPU]
  - Cell 1: Local-Only 9-Stage Waterfall (HierarchicalMapper + InvariantStageCascade) [CPU]
  - Cell 2: Confidence-Cascaded Neuro-Symbolic (gemini-3.5-flash-lite, qwen/qwen3.8-27b)
  - Cell 3: Plan-and-Execute Agent (gemini-3.5-flash-lite, qwen/qwen3.8-27b)
  - Cell 4: Autonomous ReAct Agent, T_max=6 (gemini-3.5-flash-lite, qwen/qwen3.8-27b)
  - Cell 5: 40+40 fixed seed=42 eval subsample:
      - qwen/qwen3.8-27b (T_max=6) [reuses Cell 4 cache]
      - gemini-3.5-flash-lite (T_max=12) [reuses Cell 4 cached turns 1..6]

Exports:
  - ctab_bench/cache/real_grid/<cell>_<model>.jsonl  (SHA-256 keyed, flushed every 200 OK)
  - artifacts/real_grid_per_incident.csv
  - artifacts/real_grid_summary_t6.csv  (with paired McNemar + Holm-Bonferroni p-values)
  - artifacts/real_routing_frontier_t5.csv (Table T5 threshold sweep)
"""

import os
import sys
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
import re
import gzip
import json
import time
import math
import random
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env", override=True)

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT))

from ctab import load_attack, get_canonical_benchmark, group_split, HierarchicalMapper
from ctab.cascade import InvariantStageCascade
from ctab.mitigation import get_mitigation_engine
from scripts.compute_stage7_edges import build_attack_graph, extract_iocs
from scripts.run_siem_baseline import compile_sigma_rules

OUT = ROOT / "artifacts"
OUT.mkdir(parents=True, exist_ok=True)
CORPUS_DIR = OUT / "corpus"
CACHE_DIR = ROOT / "ctab_bench" / "cache" / "real_grid"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_FILE = OUT / "real_grid_checkpoint.csv"

COMPACT_FIELDS = (
    "Timestamp", "EventID", "Image", "CommandLine",
    "ParentImage", "User", "TargetObject", "DestinationIp",
)

MITIGATION_PROMPT_RULE = (
    "Return ONLY valid MITRE ATT&CK M1xxx IDs in recommended_mitigations "
    "(e.g. M1042, M1038)."
)


class QuotaExhaustedError(RuntimeError):
    """Raised when daily API quota (RPD/TPD) is exhausted so we halt cleanly."""


# ---------------------------------------------------------------------------
# 1. Compact SOC Telemetry Formatting
# ---------------------------------------------------------------------------
def format_compact_event(ev: dict) -> str:
    raw = str(ev.get("raw_text", ""))
    kv = {}
    for part in raw.split(" | "):
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k.strip()] = v.strip()

    if "Timestamp" not in kv:
        kv["Timestamp"] = kv.get("TimeGenerated") or str(ev.get("timestamp", ""))
    if "EventID" not in kv and ev.get("event_id"):
        kv["EventID"] = str(ev.get("event_id", ""))
    if "Image" not in kv:
        kv["Image"] = kv.get("ProcessName") or kv.get("NewProcessName") or ""
    if "User" not in kv:
        kv["User"] = kv.get("AccountDisplayName") or kv.get("AccountName") or ""

    parts = []
    for fld in COMPACT_FIELDS:
        val = str(kv.get(fld, "")).strip()
        if val:
            parts.append(f"{fld}={val[:100]}")

    # If none of the process/network/registry fields were populated, include compact context
    rich_keys = {"Image", "CommandLine", "ParentImage", "TargetObject", "DestinationIp"}
    if not any(kv.get(k) for k in rich_keys):
        for extra in ("OperationName", "ActionType", "SourceName", "Message"):
            if kv.get(extra):
                parts.append(f"{extra}={str(kv[extra])[:120]}")
        if len(parts) <= 2 and raw:
            parts.append(f"Raw={raw[:160]}")

    return " | ".join(parts)[:320]


def format_incident_summary(events: list, max_events: int = 6) -> str:
    lines = []
    for idx, ev in enumerate(events[:max_events]):
        lines.append(f"- Event {idx+1}: {format_compact_event(ev)}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Resumable Per-(Cell, Model) JSONL Cache & API Dispatch
# ---------------------------------------------------------------------------
_CELL_CACHES: dict[tuple[str, str], dict[str, dict]] = {}


def _cache_path(cell_key: str, model_id: str) -> Path:
    safe_m = model_id.replace("/", "_").replace(":", "_")
    return CACHE_DIR / f"{cell_key}_{safe_m}.jsonl"


def load_cell_cache(cell_key: str, model_id: str) -> dict[str, dict]:
    key = (cell_key, model_id)
    if key in _CELL_CACHES:
        return _CELL_CACHES[key]
    cache = {}
    p = _cache_path(cell_key, model_id)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    ck = obj.get("cache_key")
                    rt = str(obj.get("response_text", "")).strip()
                    if ck and rt and rt != "{}":
                        cache[ck] = obj
                except Exception:
                    pass
    _CELL_CACHES[key] = cache
    return cache


def append_cell_cache(cell_key: str, model_id: str, rec: dict):
    p = _cache_path(cell_key, model_id)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _parse_key_pool(multi_env: str, single_env: str) -> list[str]:
    raw = (os.environ.get(multi_env, "") or os.environ.get(single_env, "")).strip().strip('"').strip("'")
    keys = [k.strip().strip('"').strip("'") for k in raw.split(",") if k.strip().strip('"').strip("'")]
    # Deduplicate preserving order
    return list(dict.fromkeys(keys))


GEMINI_KEYS = _parse_key_pool("GEMINI_API_KEYS", "GEMINI_API_KEY")
GROQ_KEYS = _parse_key_pool("GROQ_API_KEYS", "GROQ_API_KEY")
_GEMINI_KEY_IDX = 0
_GROQ_KEY_IDX = 0
_GEMINI_CLIENTS: dict[str, object] = {}
GEMINI_TYPES = None
if GEMINI_KEYS:
    from google import genai as _genai
    from google.genai import types as _gtypes
    GEMINI_TYPES = _gtypes


def _get_gemini_client():
    global _GEMINI_KEY_IDX
    if _GEMINI_KEY_IDX >= len(GEMINI_KEYS):
        raise QuotaExhaustedError(f"All {len(GEMINI_KEYS)} Gemini API keys exhausted.")
    key = GEMINI_KEYS[_GEMINI_KEY_IDX]
    if key not in _GEMINI_CLIENTS:
        _GEMINI_CLIENTS[key] = _genai.Client(api_key=key)
    return _GEMINI_CLIENTS[key]


def _rotate_gemini_key(reason: str) -> bool:
    global _GEMINI_KEY_IDX
    if _GEMINI_KEY_IDX + 1 < len(GEMINI_KEYS):
        _GEMINI_KEY_IDX += 1
        print(f"    [KEY ROTATE] Gemini key #{_GEMINI_KEY_IDX}/{len(GEMINI_KEYS)} exhausted ({reason[:80]}) -> switching to key #{_GEMINI_KEY_IDX + 1}/{len(GEMINI_KEYS)}")
        return True
    return False


def _get_groq_key() -> str:
    if _GROQ_KEY_IDX >= len(GROQ_KEYS):
        raise QuotaExhaustedError(f"All {len(GROQ_KEYS)} Groq API keys exhausted.")
    return GROQ_KEYS[_GROQ_KEY_IDX]


def _rotate_groq_key(reason: str) -> bool:
    global _GROQ_KEY_IDX
    if _GROQ_KEY_IDX + 1 < len(GROQ_KEYS):
        _GROQ_KEY_IDX += 1
        print(f"    [KEY ROTATE] Groq key #{_GROQ_KEY_IDX}/{len(GROQ_KEYS)} exhausted ({reason[:80]}) -> switching to key #{_GROQ_KEY_IDX + 1}/{len(GROQ_KEYS)}")
        return True
    return False


def _clean_json_text(raw_text: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.S).strip()
    m_json = re.search(r"\{.*\}", txt, flags=re.S)
    return m_json.group(0) if m_json else txt


def _parse_json_safe(raw_text: str, default=None):
    cleaned = _clean_json_text(raw_text)
    try:
        return json.loads(cleaned)
    except Exception:
        return default


_CACHE_ONLY = False


def call_llm_cached(
    prompt: str,
    model_id: str,
    cell_key: str,
    temperature: float = 0.0,
    max_tokens: int = 700,
    extra_lookup_cells: tuple[str, ...] = (),
):
    """
    Returns (response_text, prompt_tokens, completion_tokens, latency_ms, was_cached).
    latency_ms is measured STRICTLY around the successful 200 OK HTTP round-trip.
    """
    p_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    # Check primary cell cache and any shared read-only caches (e.g. Cell 5 -> Cell 4 turns 1..6)
    for ck_cell in (cell_key,) + tuple(extra_lookup_cells):
        c = load_cell_cache(ck_cell, model_id)
        if p_hash in c:
            entry = c[p_hash]
            lat = float(entry.get("api_latency_ms", 0.0))
            pt = int(entry.get("prompt_tokens", len(prompt.split()) * 4 // 3))
            ct = int(entry.get("completion_tokens", len(entry.get("response_text", "").split()) * 4 // 3))
            return entry["response_text"], pt, ct, lat, True

    if _CACHE_ONLY:
        raise QuotaExhaustedError("Cache-only mode: uncached prompt")

    if "gemini" in model_id.lower():
        if not GEMINI_KEYS:
            raise RuntimeError("GEMINI_API_KEYS or GEMINI_API_KEY required for Gemini execution.")
        per_key_429 = 0
        for attempt in range(20):
            client = _get_gemini_client()
            t0 = time.perf_counter()
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=GEMINI_TYPES.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                    ),
                )
                api_lat_ms = (time.perf_counter() - t0) * 1000.0
                resp_text = (resp.text or "").strip()
                if not resp_text:
                    raise RuntimeError("Empty Gemini response")
                pt = getattr(resp.usage_metadata, "prompt_token_count", 0) or (len(prompt.split()) * 4 // 3)
                ct = getattr(resp.usage_metadata, "candidates_token_count", 0) or (len(resp_text.split()) * 4 // 3)
                rec = {
                    "cache_key": p_hash,
                    "cell": cell_key,
                    "model": model_id,
                    "prompt": prompt,
                    "response_text": resp_text,
                    "prompt_tokens": int(pt),
                    "completion_tokens": int(ct),
                    "api_latency_ms": round(api_lat_ms, 2),
                    "timestamp": time.time(),
                }
                load_cell_cache(cell_key, model_id)[p_hash] = rec
                append_cell_cache(cell_key, model_id, rec)
                time.sleep(4.2)  # Pacing AFTER measuring 200 OK round-trip
                return resp_text, int(pt), int(ct), round(api_lat_ms, 2), False
            except QuotaExhaustedError:
                raise
            except Exception as e:
                err_s = str(e)
                err_l = err_s.lower()
                is_daily = any(k in err_l for k in ("requests per day", "per_day", "rpd", "daily limit", "generate_content_free_tier_requests"))
                is_auth = ("403" in err_s or "permission_denied" in err_l or "api_key_invalid" in err_l)
                is_429 = ("429" in err_s or "resource_exhausted" in err_l)
                if is_429:
                    per_key_429 += 1
                if is_daily or is_auth or (is_429 and per_key_429 >= 3):
                    if _rotate_gemini_key(err_s):
                        per_key_429 = 0
                        continue
                    raise QuotaExhaustedError(f"All {len(GEMINI_KEYS)} Gemini keys exhausted/denied: {err_s[:160]}")
                wait_s = min(90.0, 8.0 * (1.5 ** min(attempt, 6))) + random.uniform(0.0, 3.0)
                print(f"    [WAIT] Gemini ({cell_key}, key #{_GEMINI_KEY_IDX+1}/{len(GEMINI_KEYS)}) attempt {attempt+1}/20: {err_s[:100]} -> sleep {wait_s:.1f}s")
                time.sleep(wait_s)
        raise QuotaExhaustedError(f"Gemini failed after 20 retries on {cell_key}")

    elif "qwen" in model_id.lower():
        if not GROQ_KEYS:
            raise RuntimeError("GROQ_API_KEYS or GROQ_API_KEY required for Qwen execution.")
        url = "https://api.groq.com/openai/v1/chat/completions"
        content_msg = prompt if "json" in prompt.lower() else (prompt + "\nReturn output as valid JSON.")
        eff_max_tokens = max(int(max_tokens), 1600)
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": "/no_think"},
                {"role": "user", "content": content_msg},
            ],
            "temperature": temperature,
            "max_tokens": eff_max_tokens,
            "response_format": {"type": "json_object"},
        }
        per_key_429 = 0
        for attempt in range(20):
            cur_key = _get_groq_key()
            headers = {"Authorization": f"Bearer {cur_key}", "Content-Type": "application/json"}
            t0 = time.perf_counter()
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=45)
                call_lat = (time.perf_counter() - t0) * 1000.0
                if resp.status_code == 200:
                    r_json = resp.json()
                    resp_text = r_json["choices"][0]["message"]["content"]
                    # Strip any <think>...</think> block if present
                    resp_text_clean = re.sub(r"<think>.*?</think>", "", resp_text, flags=re.S).strip()
                    m_json = re.search(r"\{.*\}", resp_text_clean, flags=re.S)
                    if m_json:
                        resp_text = m_json.group(0)
                    usage = r_json.get("usage", {})
                    pt = int(usage.get("prompt_tokens", len(prompt.split()) * 4 // 3))
                    ct = int(usage.get("completion_tokens", len(resp_text.split()) * 4 // 3))
                    rec = {
                        "cache_key": p_hash,
                        "cell": cell_key,
                        "model": model_id,
                        "prompt": prompt,
                        "response_text": resp_text,
                        "prompt_tokens": pt,
                        "completion_tokens": ct,
                        "api_latency_ms": round(call_lat, 2),
                        "timestamp": time.time(),
                    }
                    load_cell_cache(cell_key, model_id)[p_hash] = rec
                    append_cell_cache(cell_key, model_id, rec)
                    time.sleep(6.0)  # Pacing AFTER measuring 200 OK round-trip
                    return resp_text, pt, ct, round(call_lat, 2), False
                elif resp.status_code == 429:
                    per_key_429 += 1
                    try:
                        err_msg = resp.json().get("error", {}).get("message", "")
                    except Exception:
                        err_msg = resp.text[:160]
                    err_l = err_msg.lower()
                    is_daily = any(k in err_l for k in ("tokens per day", "tpd", "requests per day", "rpd"))
                    if is_daily or per_key_429 >= 4:
                        if _rotate_groq_key(err_msg):
                            per_key_429 = 0
                            continue
                        raise QuotaExhaustedError(f"All {len(GROQ_KEYS)} Groq keys TPD/RPD exhausted: {err_msg[:160]}")
                    print(f"    [WAIT] Groq 429 ({cell_key}, key #{_GROQ_KEY_IDX+1}/{len(GROQ_KEYS)}) attempt {attempt+1}/20: {err_msg[:90]} -> sleep 15.0s")
                    time.sleep(15.0)
                elif resp.status_code == 400:
                    payload["max_tokens"] = max(payload["max_tokens"], 2400)
                    if attempt >= 1 and "response_format" in payload:
                        payload.pop("response_format", None)
                    print(f"    [WARN] Groq 400 ({cell_key}) attempt {attempt+1}: max_tokens={payload['max_tokens']}, json_mode={'response_format' in payload}")
                    if attempt >= 3:
                        raise RuntimeError(f"Groq 400 persisted: {resp.text[:120]}")
                    time.sleep(2.0)
                else:
                    print(f"    [WAIT] Groq {resp.status_code} ({cell_key}) attempt {attempt+1}/10: {resp.text[:80]} -> sleep 5.0s")
                    time.sleep(5.0)
            except QuotaExhaustedError:
                raise
            except Exception as e:
                print(f"    [WAIT] Groq transport ({cell_key}) attempt {attempt+1}/10: {str(e)[:80]} -> sleep 5.0s")
                time.sleep(5.0)
        raise QuotaExhaustedError(f"Groq quota/retries exhausted on {cell_key}")

    raise ValueError(f"Unsupported model_id: {model_id}")


# ---------------------------------------------------------------------------
# 3. Tools, Invariant Signals & Empirical Metrics
# ---------------------------------------------------------------------------
_SIGNALS_MEMO: dict[str, tuple[dict, list]] = {}
_LOCAL_LAT_BY_WID: dict[str, float] = {}


def extract_window_signals(events: list, mapper: HierarchicalMapper, tech_tactics: dict, wid: str | None = None):
    """
    Compute per-event Stage-3 predictions and strictly window-size-invariant Stage-8 signals.
    Never uses n_events, node_count, or edge_count.
    """
    if wid is not None and wid in _SIGNALS_MEMO:
        return _SIGNALS_MEMO[wid]
    top1_confs = []
    margins = []
    tactics = set()
    high_conf_ioc = 0.0
    event_preds = []

    for ev in events:
        txt = str(ev.get("raw_text", ""))
        ranked = mapper.ranked(txt, top_k=2, allow_abstain=True)
        top1 = ranked[0] if ranked else {"attack_id": None, "score": 0.0}
        top2 = ranked[1] if len(ranked) > 1 else None
        s1 = float(top1.get("score", 0.0))
        s2 = float(top2.get("score", 0.0)) if top2 else 0.0
        margin = max(0.0, s1 - s2)
        aid = top1.get("attack_id")

        top1_confs.append(s1)
        margins.append(margin)
        if aid and s1 >= 0.12:
            tac = tech_tactics.get(aid) or tech_tactics.get(aid.split(".")[0])
            if tac:
                tactics.add(tac)

        if re.search(r"\bCVE-\d{4}-\d{4,7}\b", txt, re.I):
            high_conf_ioc = 1.0
        else:
            iocs = extract_iocs(txt)
            if s1 >= 0.40 and any(iocs.get(k) for k in ("ips", "domains", "hashes")):
                high_conf_ioc = max(high_conf_ioc, 0.7)

        event_preds.append({
            "event": ev,
            "compact_text": format_compact_event(ev),
            "top1_aid": aid,
            "top1_score": s1,
            "margin": margin,
        })

    signals = {
        "max_top1_conf": float(max(top1_confs)) if top1_confs else 0.0,
        "mean_top2_margin": float(np.mean(margins)) if margins else 0.0,
        "unique_tactics": sorted(tactics),
        "high_conf_ioc_cve": float(high_conf_ioc),
    }
    if wid is not None:
        _SIGNALS_MEMO[wid] = (signals, event_preds)
    return signals, event_preds


def signals_from_predictions(pred_aids: list, base_signals: dict, tech_tactics: dict) -> dict:
    tactics = set()
    for aid in pred_aids:
        if aid:
            tac = tech_tactics.get(aid) or tech_tactics.get(aid.split(".")[0])
            if tac:
                tactics.add(tac)
    return {
        "max_top1_conf": base_signals["max_top1_conf"],
        "mean_top2_margin": base_signals["mean_top2_margin"],
        "unique_tactics": sorted(tactics) if tactics else base_signals["unique_tactics"],
        "high_conf_ioc_cve": base_signals["high_conf_ioc_cve"],
    }


def format_obs(obs) -> str:
    if not obs:
        return "{}"
    try:
        s = json.dumps(obs)
        return s if len(s) <= 250 else s[:250] + "..."
    except Exception:
        return str(obs)[:250]


def execute_tool(tool_name, tool_input, events, mapper, mit_engine):
    try:
        if tool_name == "extract_iocs":
            text = tool_input.get("text", "") or (events[0]["raw_text"] if events else "")
            iocs = extract_iocs(text)
            return {k: v for k, v in iocs.items() if v}

        elif tool_name == "map_attack_technique":
            text = tool_input.get("text", "") or (events[0]["raw_text"] if events else "")
            ranked = mapper.ranked(text, top_k=1, allow_abstain=True)
            if ranked and ranked[0]["attack_id"]:
                return {
                    "attack_id": ranked[0]["attack_id"],
                    "name": ranked[0].get("name", ""),
                    "score": round(float(ranked[0]["score"]), 4),
                }
            return {"attack_id": None, "name": "Abstain (Benign/OOD)", "score": 0.0}

        elif tool_name == "attribute_actor":
            techs = tool_input.get("technique_ids", [])
            return {"actor_name": "APT29" if any("T1059" in str(t) for t in techs) else "Unknown", "score": 0.6}

        elif tool_name == "search_cves":
            text = tool_input.get("text", "")
            m = re.search(r"\bCVE-\d{4}-\d{4,7}\b", text, re.I)
            return {"cve_id": m.group(0), "cvss_score": 7.5} if m else {"cve_id": None, "cvss_score": 0.0}

        elif tool_name == "build_attack_graph":
            pred_items = []
            for ev in events:
                rk = mapper.ranked(ev["raw_text"], top_k=1, allow_abstain=True)
                pred_items.append({
                    "raw_text": ev["raw_text"],
                    "timestamp": ev["timestamp"],
                    "pred_attack_id": rk[0]["attack_id"] if rk else None,
                })
            G = build_attack_graph(pred_items)
            tech_nodes = [n for n, d in G.nodes(data=True) if d.get("kind") == "technique"]
            return {"technique_nodes": tech_nodes}

        elif tool_name == "score_risk":
            from ctab.risk import compute_risk_score, BASE_WEIGHTS_V5
            comp = {
                "cvss": float(tool_input.get("cvss", 0.0)),
                "actor": float(tool_input.get("actor", 0.0)),
                "stage": float(tool_input.get("stage", 0.0)),
                "graph": float(tool_input.get("graph", 0.0)),
                "conf": float(tool_input.get("conf", 0.5)),
            }
            return compute_risk_score(comp, weights=BASE_WEIGHTS_V5)

        elif tool_name == "recommend_mitigations":
            techs = tool_input.get("technique_ids", [])
            if isinstance(techs, str):
                techs = [techs]
            recs = []
            for t in techs[:3]:
                recs.extend(mit_engine.recommend_mitigations(t, top_k=2))
            return {"mitigations": list(dict.fromkeys(recs))[:3]}

        elif tool_name == "finish_triage":
            return {"status": "concluded", "summary": tool_input}

        return {"error": f"Tool '{tool_name}' unrecognized."}
    except Exception as e:
        return {"error": str(e)}


def compute_empirical_metrics(
    pred_techs, pred_mits, is_escalated,
    executed_calls, redundant_calls, valid_calls,
    gold_chain, is_malicious, mit_engine, valid_techniques, valid_mitigations,
):
    pred_tech_set = {t for t in pred_techs if t}
    gold_set = {t for t in (gold_chain or []) if t}
    hits = len(pred_tech_set & gold_set) if gold_set else 0
    p = hits / max(1, len(pred_tech_set)) if pred_tech_set else (1.0 if not is_malicious else 0.0)
    r = hits / max(1, len(gold_set)) if gold_set else (1.0 if not is_malicious else 0.0)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

    ndcg_val = mit_engine.compute_mitigation_ndcg_from_ids(pred_mits, list(gold_set), k=3) if is_malicious else None

    all_ids = [t for t in pred_techs if t] + [m for m in pred_mits if m]
    invalid_ids = [i for i in all_ids if i not in valid_techniques and i not in valid_mitigations]
    halluc_rate = (len(invalid_ids) / len(all_ids)) if all_ids else 0.0

    tool_prec = (valid_calls / max(1, executed_calls)) if executed_calls > 0 else 1.0
    redund_rate = (redundant_calls / max(1, executed_calls)) if executed_calls > 0 else 0.0
    false_esc = int(is_escalated) if not is_malicious else 0
    mal_tp = int(is_escalated) if is_malicious else 0
    is_correct = int(bool(is_escalated) == bool(is_malicious))

    ndcg_out = round(ndcg_val, 4) if ndcg_val is not None else np.nan
    return (
        round(f1, 4), ndcg_out, round(halluc_rate, 4),
        round(tool_prec, 4), round(redund_rate, 4),
        false_esc, mal_tp, is_correct,
    )


# ---------------------------------------------------------------------------
# 4. Cell Runners
# ---------------------------------------------------------------------------
def run_siem_cell(eval_df, events_by_win, mit_engine, valid_techniques, valid_mitigations):
    print("[CPU] Running Baseline 0: Open-Source SIEM (SigmaHQ YAML Rule Matcher)...")
    rules = compile_sigma_rules()
    rows = []
    for _, r in eval_df.iterrows():
        wid = r["window_id"]
        is_mal = r["tier"] != "Tier-C"
        gold_techs = json.loads(r["techniques"]) if isinstance(r["techniques"], str) else []
        evs = events_by_win.get(wid, [])
        t0 = time.perf_counter()
        matched_techs = set()
        for ev in evs:
            txt_l = ev["raw_text"].lower()
            ev_eid = str(ev.get("event_id", ""))
            for rule in rules:
                if rule["eid"] and ev_eid and rule["eid"] != ev_eid:
                    continue
                hits = sum(1 for tok in rule["tokens"] if tok in txt_l)
                if hits >= 2 or (hits == 1 and len(rule["tokens"]) == 1 and len(rule["tokens"][0]) >= 12):
                    matched_techs.update(rule["techniques"])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        _LOCAL_LAT_BY_WID[wid] = lat_ms
        pred_techs = sorted(matched_techs)
        escalated = len(pred_techs) > 0
        pred_mits = []
        for aid in pred_techs[:3]:
            pred_mits.extend(mit_engine.recommend_mitigations(aid, top_k=2))
        pred_mits = list(dict.fromkeys(pred_mits))[:3]

        f1, ndcg, hal, prec, red, fesc, mtp, corr = compute_empirical_metrics(
            pred_techs, pred_mits, escalated, len(evs), 0, len(evs),
            gold_techs, is_mal, mit_engine, valid_techniques, valid_mitigations,
        )
        rows.append({
            "cell": "Baseline 0: Open-Source SIEM",
            "cell_id": "cell0_siem",
            "model": "sigmahq_2375",
            "incident_id": wid,
            "tier": r["tier"],
            "campaign_id": r["campaign_id"],
            "is_malicious": int(is_mal),
            "in_sub40": int(r["in_sub40"]),
            "max_steps": 1,
            "tool_calls": len(evs),
            "escalated": int(escalated),
            "is_correct": corr,
            "malicious_tp": mtp,
            "false_escalation": fesc,
            "technique_f1": f1,
            "mitigation_ndcg3": ndcg,
            "tool_precision": prec,
            "redundant_call_rate": red,
            "hallucinated_ids": hal,
            "latency_ms": round(lat_ms, 2),
            "token_cost": 0,
        })
    return rows


def run_local_cell(eval_df, events_by_win, mapper, cascade, tech_tactics, mit_engine, valid_techniques, valid_mitigations):
    print("[CPU] Running Cell 1: Local-Only 9-Stage Waterfall...")
    rows = []
    for _, r in eval_df.iterrows():
        wid = r["window_id"]
        is_mal = r["tier"] != "Tier-C"
        gold_techs = json.loads(r["techniques"]) if isinstance(r["techniques"], str) else []
        evs = events_by_win.get(wid, [])

        t0 = time.perf_counter()
        signals, ev_preds = extract_window_signals(evs, mapper, tech_tactics, wid=wid)
        valid_preds = [ep["top1_aid"] for ep in ev_preds if ep["top1_aid"] and ep["top1_score"] >= 0.12]
        dec = cascade.decide_window(signals)
        escalated = bool(dec["escalate"])

        pred_mits = []
        for aid in list(dict.fromkeys(valid_preds))[:3]:
            pred_mits.extend(mit_engine.recommend_mitigations(aid, top_k=2))
        pred_mits = list(dict.fromkeys(pred_mits))[:3]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        _LOCAL_LAT_BY_WID[wid] = lat_ms

        n_calls = len(evs) + (1 if valid_preds else 0) + min(3, len(set(valid_preds)))
        f1, ndcg, hal, prec, red, fesc, mtp, corr = compute_empirical_metrics(
            valid_preds, pred_mits, escalated, n_calls, 0, n_calls,
            gold_techs, is_mal, mit_engine, valid_techniques, valid_mitigations,
        )
        rows.append({
            "cell": "Cell 1: Local-Only Waterfall",
            "cell_id": "cell1_local",
            "model": "local_cpu",
            "incident_id": wid,
            "tier": r["tier"],
            "campaign_id": r["campaign_id"],
            "is_malicious": int(is_mal),
            "in_sub40": int(r["in_sub40"]),
            "max_steps": 9,
            "tool_calls": n_calls,
            "escalated": int(escalated),
            "is_correct": corr,
            "malicious_tp": mtp,
            "false_escalation": fesc,
            "technique_f1": f1,
            "mitigation_ndcg3": ndcg,
            "tool_precision": prec,
            "redundant_call_rate": red,
            "hallucinated_ids": hal,
            "latency_ms": round(lat_ms, 2),
            "token_cost": 0,
        })
    return rows


def run_cascade_incident(r, evs, model_id, mapper, cascade, tech_tactics, mit_engine, valid_techniques, valid_mitigations):
    wid = r["window_id"]
    is_mal = r["tier"] != "Tier-C"
    gold_techs = json.loads(r["techniques"]) if isinstance(r["techniques"], str) else []

    t0_local = time.perf_counter()
    signals, ev_preds = extract_window_signals(evs, mapper, tech_tactics, wid=wid)
    local_cpu_ms = (time.perf_counter() - t0_local) * 1000.0
    if local_cpu_ms < 0.05 and wid in _LOCAL_LAT_BY_WID:
        local_cpu_ms = _LOCAL_LAT_BY_WID[wid]

    casc_preds = []
    casc_calls = 0
    casc_valid = 0
    casc_redundant = 0
    remote_lat = 0.0
    total_tokens = 0
    llm_escalated_events = 0

    for ep in ev_preds:
        casc_calls += 1
        aid = ep["top1_aid"]
        s1 = ep["top1_score"]
        margin = ep["margin"]

        if aid is None or s1 < 0.12:
            casc_preds.append(None)
            casc_valid += 1
        elif margin < cascade.theta_3:
            casc_calls += 1
            llm_escalated_events += 1
            prompt = (
                "You are an expert cybersecurity triage system. Map the following compact SOC telemetry event "
                "to its exact MITRE ATT&CK technique ID (e.g. T1059.001, T1003.001, T1021.001) or null if benign:\n\n"
                f"Event: {ep['compact_text']}\n\n"
                "Respond with strict JSON:\n"
                "{\"predictions\": [\"T...\"]}"
            )
            r_text, pt, ct, lat, _ = call_llm_cached(
                prompt, model_id, cell_key="cell2_cascade", max_tokens=700,
            )
            remote_lat += lat
            total_tokens += (pt + ct)
            try:
                d = json.loads(r_text)
                preds = d.get("predictions", [])
            except Exception:
                preds = re.findall(r"\bT\d{4}(?:\.\d{3})?\b", r_text)
            pred_aid = str(preds[0]).strip().upper() if preds and preds[0] else None
            casc_preds.append(pred_aid or aid)
            if pred_aid:
                casc_valid += 1
            else:
                casc_redundant += 1
        else:
            casc_preds.append(aid)
            casc_valid += 1

    valid_casc = [p for p in casc_preds if p]
    upd_signals = signals_from_predictions(valid_casc, signals, tech_tactics)
    dec = cascade.decide_window(upd_signals)
    escalated = bool(dec["escalate"])

    casc_mits = []
    for a in list(dict.fromkeys(valid_casc))[:3]:
        m = mit_engine.recommend_mitigations(a, top_k=2)
        casc_mits.extend(m)
        casc_calls += 1
        if m:
            casc_valid += 1
        else:
            casc_redundant += 1
    casc_mits = list(dict.fromkeys(casc_mits))[:3]

    f1, ndcg, hal, prec, red, fesc, mtp, corr = compute_empirical_metrics(
        valid_casc, casc_mits, escalated, casc_calls, casc_redundant, casc_valid,
        gold_techs, is_mal, mit_engine, valid_techniques, valid_mitigations,
    )
    return {
        "cell": f"Cell 2: Confidence-Cascaded ({model_id})",
        "cell_id": "cell2_cascade",
        "model": model_id,
        "incident_id": wid,
        "tier": r["tier"],
        "campaign_id": r["campaign_id"],
        "is_malicious": int(is_mal),
        "in_sub40": int(r["in_sub40"]),
        "max_steps": 9,
        "tool_calls": casc_calls,
        "escalated": int(escalated),
        "is_correct": corr,
        "malicious_tp": mtp,
        "false_escalation": fesc,
        "technique_f1": f1,
        "mitigation_ndcg3": ndcg,
        "tool_precision": prec,
        "redundant_call_rate": red,
        "hallucinated_ids": hal,
        "latency_ms": round(local_cpu_ms + remote_lat, 2),
        "token_cost": total_tokens,
    }


def run_pne_incident(r, evs, model_id, mapper, mit_engine, valid_techniques, valid_mitigations):
    wid = r["window_id"]
    is_mal = r["tier"] != "Tier-C"
    gold_techs = json.loads(r["techniques"]) if isinstance(r["techniques"], str) else []
    alert_summary = format_incident_summary(evs, max_events=6)

    planner_prompt = f"""You are an expert Tier-3 cybersecurity triage planner analyzing an incident.
Incident ID: {wid}
Incident Alerts:
{alert_summary}

Available Analysis Tools:
1. "extract_iocs": {{"text": "<alert text>"}}
2. "map_attack_technique": {{"text": "<alert text>"}}
3. "attribute_actor": {{"technique_ids": ["T..."]}}
4. "search_cves": {{"text": "<alert text>"}}
5. "build_attack_graph": {{}}
6. "score_risk": {{"cvss": 0.0, "actor": 0.0, "stage": 0.5, "graph": 0.4, "conf": 0.8}}
7. "recommend_mitigations": {{"technique_ids": ["T..."]}}

Create a structured diagnostic plan of up to 6 tool calls to determine if this incident is malicious, identify ATT&CK techniques, and recommend mitigations.
Output valid JSON:
{{"thought": "<reasoning>", "plan": [{{"tool": "<tool_name>", "tool_input": {{...}}}}, ...]}}"""

    p_resp, pt1, ct1, lat1, _ = call_llm_cached(
        planner_prompt, model_id, cell_key="cell3_pne", max_tokens=700,
    )
    try:
        plan_data = json.loads(p_resp)
        plan_steps = plan_data.get("plan", [])
        if not isinstance(plan_steps, list):
            plan_steps = []
    except Exception:
        plan_steps = []

    t0_exec = time.perf_counter()
    obs_list = []
    pne_calls, pne_redundant, pne_valid = 0, 0, 0
    seen_sigs = set()
    valid_tools = {
        "extract_iocs", "map_attack_technique", "attribute_actor",
        "search_cves", "build_attack_graph", "score_risk", "recommend_mitigations",
    }
    for step in plan_steps[:6]:
        if not isinstance(step, dict):
            continue
        tool = step.get("tool")
        inp = step.get("tool_input", {}) if isinstance(step.get("tool_input"), dict) else {}
        if tool not in valid_tools:
            continue
        pne_calls += 1
        sig = (tool, json.dumps(inp, sort_keys=True))
        if sig in seen_sigs:
            pne_redundant += 1
        seen_sigs.add(sig)
        obs = execute_tool(tool, inp, evs, mapper, mit_engine)
        if obs and not obs.get("error"):
            pne_valid += 1
        else:
            pne_redundant += 1
        obs_list.append({"tool": tool, "obs": obs})
    exec_lat = (time.perf_counter() - t0_exec) * 1000.0

    obs_summary = json.dumps(obs_list[:6], indent=1)
    synth_prompt = f"""You are an expert Tier-3 cybersecurity synthesizer concluding an incident triage.
Incident ID: {wid}
Incident Alerts:
{alert_summary}

Tool Execution Findings:
{obs_summary}

Synthesize your diagnostic findings into final triage verdicts.
{MITIGATION_PROMPT_RULE}
Output strictly JSON:
{{"is_malicious": bool, "identified_techniques": ["T..."], "recommended_mitigations": ["M1042", "M1038"], "risk_level": "Low|Medium|High|Critical", "rationale": "..."}}"""

    s_resp, pt2, ct2, lat2, _ = call_llm_cached(
        synth_prompt, model_id, cell_key="cell3_pne", max_tokens=700,
    )
    try:
        synth_data = json.loads(s_resp)
    except Exception:
        synth_data = {"is_malicious": False, "identified_techniques": [], "recommended_mitigations": [], "risk_level": "Low"}

    pne_techs = [str(t).strip().upper() for t in synth_data.get("identified_techniques", []) if t]
    pne_mits = [str(m).strip().upper() for m in synth_data.get("recommended_mitigations", []) if m]
    pne_escalated = bool(synth_data.get("is_malicious", False)) or str(synth_data.get("risk_level", "")).lower() in ("high", "critical")

    f1, ndcg, hal, prec, red, fesc, mtp, corr = compute_empirical_metrics(
        pne_techs, pne_mits, pne_escalated, pne_calls, pne_redundant, pne_valid,
        gold_techs, is_mal, mit_engine, valid_techniques, valid_mitigations,
    )
    return {
        "cell": f"Cell 3: Plan-and-Execute ({model_id})",
        "cell_id": "cell3_pne",
        "model": model_id,
        "incident_id": wid,
        "tier": r["tier"],
        "campaign_id": r["campaign_id"],
        "is_malicious": int(is_mal),
        "in_sub40": int(r["in_sub40"]),
        "max_steps": 6,
        "tool_calls": pne_calls,
        "escalated": int(pne_escalated),
        "is_correct": corr,
        "malicious_tp": mtp,
        "false_escalation": fesc,
        "technique_f1": f1,
        "mitigation_ndcg3": ndcg,
        "tool_precision": prec,
        "redundant_call_rate": red,
        "hallucinated_ids": hal,
        "latency_ms": round(lat1 + exec_lat + lat2, 2),
        "token_cost": pt1 + ct1 + pt2 + ct2,
    }


def run_react_incident(
    r, evs, model_id, t_max, cell_id, cell_label,
    mapper, mit_engine, valid_techniques, valid_mitigations,
    extra_lookup_cells=(),
):
    wid = r["window_id"]
    is_mal = r["tier"] != "Tier-C"
    gold_techs = json.loads(r["techniques"]) if isinstance(r["techniques"], str) else []
    alert_summary = format_incident_summary(evs, max_events=6)

    history = []
    total_tokens = 0
    total_latency = 0.0
    tool_calls = 0
    redundant = 0
    valid = 0
    seen_calls = set()
    final_verdict = None

    for step in range(t_max):
        hist_str = (
            "\n".join(
                f"Step {h['step']}: Action={h['action']}, Input={json.dumps(h['input'])[:120]}, Obs={format_obs(h['obs'])}"[:300]
                for h in history
            )
            if history else "No actions taken yet."
        )
        prompt = f"""You are an autonomous Tier-3 SOC cybersecurity ReAct triage agent investigating an incident.
Incident ID: {wid}
Incident Alerts:
{alert_summary}

History of actions taken so far:
{hist_str}

Available Tools:
1. "extract_iocs": {{"text": "<alert text>"}} -> extracts IP, domain, hash, process
2. "map_attack_technique": {{"text": "<alert text>"}} -> maps text to ATT&CK technique ID
3. "attribute_actor": {{"technique_ids": ["T..."]}} -> attributes threat actor
4. "search_cves": {{"text": "<alert text>"}} -> searches for CVEs and CVSS score
5. "build_attack_graph": {{}} -> builds provenance graph across alerts
6. "score_risk": {{"cvss": 0.0, "actor": 0.0, "stage": 0.5, "graph": 0.4, "conf": 0.8}} -> computes calibrated risk score
7. "recommend_mitigations": {{"technique_ids": ["T..."]}} -> retrieves ranked mitigations
8. "finish_triage": {{"is_malicious": bool, "identified_techniques": ["T..."], "recommended_mitigations": ["M1042", "M1038"], "risk_level": "Low|Medium|High|Critical", "rationale": "..."}} -> concludes triage

{MITIGATION_PROMPT_RULE}
Select the next action as strict JSON:
{{"thought": "<reasoning>", "action": "<tool_name>", "action_input": {{...}}}}"""

        r_text, pt, ct, lat, _ = call_llm_cached(
            prompt, model_id, cell_key=cell_id, max_tokens=700,
            extra_lookup_cells=extra_lookup_cells,
        )
        total_tokens += (pt + ct)
        total_latency += lat

        dec = _parse_json_safe(r_text)
        if isinstance(dec, list) and dec:
            dec = dec[0]
        if not isinstance(dec, dict):
            # Regex fallback after stripping <think>...</think>
            cleaned_rt = _clean_json_text(r_text)
            t_hits = re.findall(r"\bT\d{4}(?:\.\d{3})?\b", cleaned_rt.upper())
            m_hits = re.findall(r"\bM\d{4}\b", cleaned_rt.upper())
            dec = {"action": "finish_triage", "action_input": {"is_malicious": bool(t_hits), "identified_techniques": list(dict.fromkeys(t_hits)), "recommended_mitigations": list(dict.fromkeys(m_hits)), "risk_level": "High" if t_hits else "Low"}}

        act = dec.get("action", "finish_triage")
        act_inp = dec.get("action_input", {}) if isinstance(dec.get("action_input"), dict) else {}
        tool_calls += 1

        sig = (act, json.dumps(act_inp, sort_keys=True))
        if sig in seen_calls:
            redundant += 1
        seen_calls.add(sig)

        if act == "finish_triage":
            final_verdict = act_inp
            valid += 1
            break

        obs = execute_tool(act, act_inp, evs, mapper, mit_engine)
        if obs and not obs.get("error"):
            valid += 1
        else:
            redundant += 1

        history.append({"step": step + 1, "action": act, "input": act_inp, "obs": obs})

    if final_verdict is None:
        disc_techs, disc_mits = [], []
        for h in history:
            if h["action"] == "map_attack_technique" and isinstance(h.get("obs"), dict):
                if h["obs"].get("attack_id"):
                    disc_techs.append(h["obs"]["attack_id"])
            elif h["action"] == "build_attack_graph" and isinstance(h.get("obs"), dict):
                disc_techs.extend(h["obs"].get("technique_nodes", []))
            elif h["action"] == "recommend_mitigations" and isinstance(h.get("obs"), dict):
                disc_mits.extend(h["obs"].get("mitigations", []))
        final_verdict = {
            "is_malicious": bool(disc_techs),
            "identified_techniques": list(dict.fromkeys(disc_techs)),
            "recommended_mitigations": list(dict.fromkeys(disc_mits)),
            "risk_level": "High" if disc_techs else "Low",
        }

    r_techs = [str(t).strip().upper() for t in final_verdict.get("identified_techniques", []) if t]
    r_mits = [str(m).strip().upper() for m in final_verdict.get("recommended_mitigations", []) if m]
    r_esc = bool(final_verdict.get("is_malicious", False)) or str(final_verdict.get("risk_level", "")).lower() in ("high", "critical")

    f1, ndcg, hal, prec, red, fesc, mtp, corr = compute_empirical_metrics(
        r_techs, r_mits, r_esc, tool_calls, redundant, valid,
        gold_techs, is_mal, mit_engine, valid_techniques, valid_mitigations,
    )
    return {
        "cell": cell_label,
        "cell_id": cell_id,
        "model": model_id,
        "incident_id": wid,
        "tier": r["tier"],
        "campaign_id": r["campaign_id"],
        "is_malicious": int(is_mal),
        "in_sub40": int(r["in_sub40"]),
        "max_steps": t_max,
        "tool_calls": tool_calls,
        "escalated": int(r_esc),
        "is_correct": corr,
        "malicious_tp": mtp,
        "false_escalation": fesc,
        "technique_f1": f1,
        "mitigation_ndcg3": ndcg,
        "tool_precision": prec,
        "redundant_call_rate": red,
        "hallucinated_ids": hal,
        "latency_ms": round(total_latency, 2),
        "token_cost": total_tokens,
    }


# ---------------------------------------------------------------------------
# 5. Table T5 Routing Frontier & Table T6 McNemar + Holm-Bonferroni
# ---------------------------------------------------------------------------
def build_routing_frontier_t5(
    eval_df, events_by_win, mapper, cascade, tech_tactics,
    mit_engine, valid_techniques, valid_mitigations,
    local_lat_by_wid: dict, cell2_gem_rows: list | None = None,
):
    """
    Table T5: Compare Single Global Threshold (Stage-8 only, theta_3=0.0) vs Per-Stage Gate
    (Stage-3 theta_3 + Stage-8 theta_8) across [0.25, 0.35, 0.45, 0.55, 0.65, theta_8*, 0.75]
    on the 240 eval windows, reporting p50/p95 latency_ms and mean_tokens.
    """
    cell2_map = {r["incident_id"]: r for r in (cell2_gem_rows or [])}
    precomputed = []
    for _, r in eval_df.iterrows():
        wid = r["window_id"]
        is_mal = r["tier"] != "Tier-C"
        gold_techs = json.loads(r["techniques"]) if isinstance(r["techniques"], str) else []
        evs = events_by_win.get(wid, [])
        signals, ev_preds = extract_window_signals(evs, mapper, tech_tactics, wid=wid)
        lat_ms = float(local_lat_by_wid.get(wid, 0.0))
        valid_preds = [ep["top1_aid"] for ep in ev_preds if ep["top1_aid"] and ep["top1_score"] >= 0.12]
        f1, _, _, _, _, _, _, _ = compute_empirical_metrics(
            valid_preds, [], False, len(evs), 0, len(evs),
            gold_techs, is_mal, mit_engine, valid_techniques, valid_mitigations,
        )
        c2 = cell2_map.get(wid)
        precomputed.append({
            "is_mal": is_mal,
            "signals": signals,
            "f1": float(c2["technique_f1"]) if c2 else f1,
            "cpu_lat_ms": lat_ms,
            "casc_lat_ms": float(c2["latency_ms"]) if c2 else lat_ms,
            "casc_tokens": float(c2["token_cost"]) if c2 else 0.0,
        })

    thresholds = sorted(set([0.25, 0.35, 0.45, 0.55, 0.65, round(cascade.theta_8, 4), 0.75]))
    t5_rows = []
    for gate_mode, t3_val in [("Single Global Threshold", 0.0), ("Per-Stage Gate", cascade.theta_3)]:
        for t8 in thresholds:
            c_tmp = InvariantStageCascade(theta_3=t3_val, theta_8=t8)
            mal_tp, n_mal = 0, 0
            ben_fp, n_ben = 0, 0
            f1s, lats, toks = [], [], []
            for item in precomputed:
                dec = c_tmp.decide_window(item["signals"])
                esc = bool(dec["escalate"])
                if item["is_mal"]:
                    n_mal += 1
                    mal_tp += int(esc)
                else:
                    n_ben += 1
                    ben_fp += int(esc)
                f1s.append(item["f1"])
                if gate_mode == "Per-Stage Gate" and esc:
                    lats.append(max(item["cpu_lat_ms"], item["casc_lat_ms"]))
                    toks.append(item["casc_tokens"])
                elif gate_mode == "Single Global Threshold" and esc:
                    lats.append(max(item["cpu_lat_ms"], item["casc_lat_ms"]))
                    toks.append(item["casc_tokens"])
                else:
                    lats.append(item["cpu_lat_ms"])
                    toks.append(0.0)
            esc_rate = (mal_tp + ben_fp) / max(1, n_mal + n_ben)
            t5_rows.append({
                "gate_mode": gate_mode,
                "theta_3": round(t3_val, 4),
                "theta_8": round(t8, 4),
                "is_calib_selected": int(gate_mode == "Per-Stage Gate" and abs(t8 - cascade.theta_8) < 1e-6),
                "n_eval": n_mal + n_ben,
                "escalation_rate_pct": round(esc_rate * 100.0, 2),
                "malicious_recall": round(mal_tp / max(1, n_mal), 4),
                "benign_fer": round(ben_fp / max(1, n_ben), 4),
                "technique_f1": round(float(np.mean(f1s)), 4),
                "p50_latency_ms": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
                "mean_tokens": round(float(np.mean(toks)), 1) if toks else 0.0,
            })
    return pd.DataFrame(t5_rows)


def exact_mcnemar_p(corr_a: np.ndarray, corr_b: np.ndarray) -> float:
    b = int(np.sum((corr_a == 1) & (corr_b == 0)))
    c = int(np.sum((corr_a == 0) & (corr_b == 1)))
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


def campaign_bootstrap_ci(grp: pd.DataFrame, col: str, B: int = 2000, seed: int = 42) -> str:
    """Campaign-clustered 95% bootstrap CI resampling campaign_id with replacement."""
    if grp.empty or col not in grp.columns:
        return "[nan, nan]"
    sub = grp[grp[col].notna()].copy()
    if sub.empty:
        return "[nan, nan]"
    campaigns = sub["campaign_id"].unique()
    if len(campaigns) < 2:
        val = float(sub[col].mean())
        return f"[{val:.4f}, {val:.4f}]"
    by_camp = [sub.loc[sub["campaign_id"] == c, col].to_numpy(dtype=float) for c in campaigns]
    rng = np.random.RandomState(seed)
    n_c = len(by_camp)
    means = np.empty(B, dtype=float)
    for b in range(B):
        idxs = rng.randint(0, n_c, size=n_c)
        vals = np.concatenate([by_camp[i] for i in idxs])
        means[b] = float(np.mean(vals))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"[{lo:.4f}, {hi:.4f}]"


def build_summary_t6(df_per_inc: pd.DataFrame) -> pd.DataFrame:
    if df_per_inc.empty:
        return pd.DataFrame()

    local_map = {}
    siem_map = {}
    sub_local = df_per_inc[df_per_inc["cell_id"] == "cell1_local"]
    for _, r in sub_local.iterrows():
        local_map[r["incident_id"]] = int(r["is_correct"])
    sub_siem = df_per_inc[df_per_inc["cell_id"] == "cell0_siem"]
    for _, r in sub_siem.iterrows():
        siem_map[r["incident_id"]] = int(r["is_correct"])

    summary_rows = []
    for (cell_id, model), grp in df_per_inc.groupby(["cell_id", "model"], sort=False):
        mal = grp[grp["is_malicious"] == 1]
        ben = grp[grp["is_malicious"] == 0]
        p_loc = np.nan
        p_siem = np.nan

        if cell_id != "cell1_local" and local_map:
            common = [i for i in grp["incident_id"] if i in local_map]
            if common:
                g_idx = grp.set_index("incident_id").loc[common]
                a = g_idx["is_correct"].to_numpy(dtype=int)
                b = np.array([local_map[i] for i in common], dtype=int)
                p_loc = exact_mcnemar_p(a, b)

        if cell_id != "cell0_siem" and siem_map:
            common = [i for i in grp["incident_id"] if i in siem_map]
            if common:
                g_idx = grp.set_index("incident_id").loc[common]
                a = g_idx["is_correct"].to_numpy(dtype=int)
                b = np.array([siem_map[i] for i in common], dtype=int)
                p_siem = exact_mcnemar_p(a, b)

        summary_rows.append({
            "cell_id": cell_id,
            "cell": grp["cell"].iloc[0],
            "model": model,
            "n_eval": len(grp),
            "n_malicious": len(mal),
            "n_benign": len(ben),
            "malicious_recall": round(float(mal["malicious_tp"].mean()), 4) if not mal.empty else np.nan,
            "malicious_recall_ci95": campaign_bootstrap_ci(mal, "malicious_tp"),
            "benign_fer": round(float(ben["false_escalation"].mean()), 4) if not ben.empty else np.nan,
            "benign_fer_ci95": campaign_bootstrap_ci(ben, "false_escalation"),
            "accuracy": round(float(grp["is_correct"].mean()), 4),
            "accuracy_ci95": campaign_bootstrap_ci(grp, "is_correct"),
            "technique_f1": round(float(grp["technique_f1"].mean()), 4),
            "technique_f1_ci95": campaign_bootstrap_ci(grp, "technique_f1"),
            "mitigation_ndcg3": round(float(mal["mitigation_ndcg3"].mean(skipna=True)), 4) if not mal.empty else np.nan,
            "mitigation_ndcg3_ci95": campaign_bootstrap_ci(mal, "mitigation_ndcg3"),
            "tool_precision": round(float(grp["tool_precision"].mean()), 4),
            "redundant_call_rate": round(float(grp["redundant_call_rate"].mean()), 4),
            "hallucinated_ids": round(float(grp["hallucinated_ids"].mean()), 4),
            "latency_ms": round(float(grp["latency_ms"].mean()), 2),
            "tokens_mean": round(float(grp["token_cost"].mean()), 1),
            "p_mcnemar_vs_local": p_loc,
            "p_mcnemar_vs_siem": p_siem,
        })

    df_sum = pd.DataFrame(summary_rows)
    for raw_col, holm_col in [("p_mcnemar_vs_local", "p_holm_vs_local"), ("p_mcnemar_vs_siem", "p_holm_vs_siem")]:
        mask = df_sum[raw_col].notna()
        df_sum[holm_col] = np.nan
        if mask.sum() > 0:
            _, corr_p, _, _ = multipletests(df_sum.loc[mask, raw_col].values, method="holm")
            df_sum.loc[mask, holm_col] = np.round(corr_p, 6)
        df_sum.loc[mask, raw_col] = np.round(df_sum.loc[mask, raw_col], 6)
    return df_sum


# ---------------------------------------------------------------------------
# 6. Main Orchestration
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-incidents", type=int, default=None, help="Optional cap for smoke testing")
    parser.add_argument("--skip-gemini", action="store_true")
    parser.add_argument("--skip-groq", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    global _CACHE_ONLY
    _CACHE_ONLY = args.cache_only

    print("[1/6] Loading ATT&CK KB, MitigationEngine, and Fold-0 HierarchicalMapper...")
    df_techniques, _, _, _ = load_attack()
    bench_df = get_canonical_benchmark()
    tr, _, _ = group_split(bench_df, seed=7)
    mapper = HierarchicalMapper(df_techniques, tr, alpha=0.65, C=8.0, auto_tune_alpha=True)
    mit_engine = get_mitigation_engine()
    valid_techniques = set(df_techniques["attack_id"].unique())
    valid_mitigations = set(mit_engine.valid_mitigations)
    tech_tactics = dict(mit_engine.tech_tactics)

    print("[2/6] Loading locked corpus (incidents.csv + events.jsonl.gz)...")
    df_inc = pd.read_csv(CORPUS_DIR / "incidents.csv")
    events_by_win = defaultdict(list)
    with gzip.open(CORPUS_DIR / "events.jsonl.gz", "rt", encoding="utf-8") as gz:
        for line in gz:
            if line.strip():
                ev = json.loads(line)
                events_by_win[ev["window_id"]].append(ev)

    # Fit InvariantStageCascade strictly on calib (Tier-A + Tier-C)
    calib_df = df_inc[(df_inc["split"] == "calib") & (df_inc["tier"].isin(["Tier-A", "Tier-C"]))].copy()
    calib_records = []
    for _, r in calib_df.iterrows():
        sig, _ = extract_window_signals(events_by_win.get(r["window_id"], []), mapper, tech_tactics)
        sig["is_malicious"] = bool(r["tier"] != "Tier-C")
        sig["split"] = "calib"
        calib_records.append(sig)
    cascade = InvariantStageCascade.fit_on_calib(calib_records, target_benign_fer=0.05)
    print(f"  [+] Fitted InvariantStageCascade on calib (n={len(calib_records)}): theta_3={cascade.theta_3}, theta_8={cascade.theta_8}")

    # Build 120+120 eval set and 40+40 fixed seed=42 subsample
    eval_a = df_inc[(df_inc["split"] == "eval") & (df_inc["tier"] == "Tier-A")].copy()
    eval_c = df_inc[(df_inc["split"] == "eval") & (df_inc["tier"] == "Tier-C")].copy()
    assert len(eval_a) == 120 and len(eval_c) == 120, f"Expected 120+120 eval, got {len(eval_a)}+{len(eval_c)}"

    sub_a = eval_a.sample(n=40, random_state=42)
    sub_c = eval_c.sample(n=40, random_state=42)
    sub40_ids = set(sub_a["window_id"]).union(set(sub_c["window_id"]))

    # Order eval_df with the 40+40 subsample first so Cell 5 coverage is prioritized
    eval_all = pd.concat([eval_a, eval_c], ignore_index=True)
    eval_all["in_sub40"] = eval_all["window_id"].isin(sub40_ids).astype(int)
    eval_all = eval_all.sort_values(by=["in_sub40", "tier", "window_id"], ascending=[False, True, True]).reset_index(drop=True)
    if args.max_incidents is not None:
        eval_all = eval_all.head(args.max_incidents).copy()
    n_target = len(eval_all)
    print(f"  [+] Eval set ready: {n_target} incidents (40+40 sub40 prioritized first).")

    # Load checkpoint if present (drop cut cell3_pne|qwen and re-score cell1_local & cell2_cascade at new theta_8*)
    rows_by_key: dict[tuple[str, str, str], dict] = {}
    if CHECKPOINT_FILE.exists():
        try:
            df_cp = pd.read_csv(CHECKPOINT_FILE)
            for rec in df_cp.to_dict("records"):
                cid, mod = rec["cell_id"], rec["model"]
                if cid == "cell3_pne" and mod == "qwen/qwen3.8-27b":
                    continue
                rows_by_key[(cid, mod, rec["incident_id"])] = rec
            print(f"  [+] Resumed checkpoint with {len(rows_by_key)} kept rows (cell1/cell2 will re-score from cache).")
        except Exception as e:
            print(f"  [!] Checkpoint load warning: {e}")

    def save_checkpoint():
        if rows_by_key:
            pd.DataFrame(list(rows_by_key.values())).to_csv(CHECKPOINT_FILE, index=False)

    # CPU Cells: Baseline 0 & Cell 1
    print("[3/6] Executing CPU cells (Baseline 0 SIEM + Cell 1 Local-Only)...")
    for rec in run_siem_cell(eval_all, events_by_win, mit_engine, valid_techniques, valid_mitigations):
        rows_by_key[(rec["cell_id"], rec["model"], rec["incident_id"])] = rec
    for rec in run_local_cell(eval_all, events_by_win, mapper, cascade, tech_tactics, mit_engine, valid_techniques, valid_mitigations):
        rows_by_key[(rec["cell_id"], rec["model"], rec["incident_id"])] = rec
    save_checkpoint()

    # Re-score Cell 2 from cache at new calib-selected theta_8* (0 new API calls if cached)
    print("[4/6] Re-scoring Cell 2 (Cascade) from cache and exporting Table T5...")
    quota_notes = []

    def run_cell_list(model_id: str, cell_list: tuple[str, ...]):
        for cell_id in cell_list:
            done_cnt = sum(1 for _, r in eval_all.iterrows() if (cell_id, model_id, r["window_id"]) in rows_by_key)
            print(f"  [*] {cell_id} | {model_id}: {done_cnt}/{n_target} already checkpointed.")
            for idx, r in eval_all.iterrows():
                wid = r["window_id"]
                if (cell_id, model_id, wid) in rows_by_key:
                    continue
                evs = events_by_win.get(wid, [])
                try:
                    if cell_id == "cell2_cascade":
                        rec = run_cascade_incident(r, evs, model_id, mapper, cascade, tech_tactics, mit_engine, valid_techniques, valid_mitigations)
                    elif cell_id == "cell3_pne":
                        rec = run_pne_incident(r, evs, model_id, mapper, mit_engine, valid_techniques, valid_mitigations)
                    else:
                        rec = run_react_incident(
                            r, evs, model_id, 6, "cell4_react6",
                            f"Autonomous ReAct Agent ({model_id}, T_max=6)",
                            mapper, mit_engine, valid_techniques, valid_mitigations,
                        )
                    rows_by_key[(cell_id, model_id, wid)] = rec
                    save_checkpoint()
                    if (idx + 1) % 10 == 0 or (idx + 1) == n_target:
                        cur = sum(1 for _, rr in eval_all.iterrows() if (cell_id, model_id, rr["window_id"]) in rows_by_key)
                        print(f"    [{cell_id} | {model_id}] {cur}/{n_target} done (last={wid}, lat={rec['latency_ms']}ms)")
                except QuotaExhaustedError as qe:
                    save_checkpoint()
                    cur = sum(1 for _, rr in eval_all.iterrows() if (cell_id, model_id, rr["window_id"]) in rows_by_key)
                    msg = f"{cell_id} | {model_id} halted cleanly on quota at {cur}/{n_target}: {qe}"
                    print(f"    [QUOTA HALT] {msg}")
                    quota_notes.append(msg)
                    return False
        return True

    if not args.skip_gemini:
        run_cell_list("gemini-3.5-flash-lite", ("cell2_cascade",))
    if not args.skip_groq:
        run_cell_list("qwen/qwen3.8-27b", ("cell2_cascade",))

    cell2_gem_rows = [v for (cid, mod, _), v in rows_by_key.items() if cid == "cell2_cascade" and mod == "gemini-3.5-flash-lite"]
    df_t5 = build_routing_frontier_t5(
        eval_all, events_by_win, mapper, cascade, tech_tactics,
        mit_engine, valid_techniques, valid_mitigations,
        _LOCAL_LAT_BY_WID, cell2_gem_rows=cell2_gem_rows,
    )
    df_t5.to_csv(OUT / "real_routing_frontier_t5.csv", index=False)

    # LLM Cells: Cell 3 (Gemini), Cell 4 (Gemini), Cell 5 (Qwen T=6 + Gemini T=12 on 40+40 sub40)
    print("[5/6] Executing remaining LLM cells (Cell 3/4 Gemini + Cell 5 40+40 sub40)...")
    sub40_df = eval_all[eval_all["in_sub40"] == 1].copy()
    n_sub = len(sub40_df)

    if not args.skip_gemini:
        ok_gem = run_cell_list("gemini-3.5-flash-lite", ("cell3_pne", "cell4_react6"))
        if ok_gem:
            for idx, r in sub40_df.iterrows():
                wid = r["window_id"]
                if ("cell5_react12_sub40", "gemini-3.5-flash-lite", wid) in rows_by_key:
                    continue
                evs = events_by_win.get(wid, [])
                try:
                    rec = run_react_incident(
                        r, evs, "gemini-3.5-flash-lite", 12, "cell5_react12_sub40",
                        "Cell 5: ReAct Sub40 (gemini-3.5-flash-lite, T_max=12)",
                        mapper, mit_engine, valid_techniques, valid_mitigations,
                        extra_lookup_cells=("cell4_react6",),
                    )
                    rows_by_key[("cell5_react12_sub40", "gemini-3.5-flash-lite", wid)] = rec
                    save_checkpoint()
                except QuotaExhaustedError as qe:
                    save_checkpoint()
                    cur = sum(1 for _, rr in sub40_df.iterrows() if ("cell5_react12_sub40", "gemini-3.5-flash-lite", rr["window_id"]) in rows_by_key)
                    msg = f"cell5_react12_sub40 | gemini-3.5-flash-lite halted on quota at {cur}/{n_sub}: {qe}"
                    print(f"    [QUOTA HALT] {msg}")
                    quota_notes.append(msg)
                    break

    if not args.skip_groq:
        for idx, r in sub40_df.iterrows():
            wid = r["window_id"]
            if ("cell5_react6_sub40", "qwen/qwen3.8-27b", wid) in rows_by_key:
                continue
            evs = events_by_win.get(wid, [])
            try:
                rec = run_react_incident(
                    r, evs, "qwen/qwen3.8-27b", 6, "cell5_react6_sub40",
                    "Cell 5: ReAct Sub40 (qwen/qwen3.8-27b, T_max=6)",
                    mapper, mit_engine, valid_techniques, valid_mitigations,
                )
                rows_by_key[("cell5_react6_sub40", "qwen/qwen3.8-27b", wid)] = rec
                save_checkpoint()
                cur = sum(1 for _, rr in sub40_df.iterrows() if ("cell5_react6_sub40", "qwen/qwen3.8-27b", rr["window_id"]) in rows_by_key)
                if cur % 10 == 0 or cur == n_sub:
                    print(f"    [cell5_react6_sub40 | qwen/qwen3.8-27b] {cur}/{n_sub} done (last={wid}, lat={rec['latency_ms']}ms)")
            except QuotaExhaustedError as qe:
                save_checkpoint()
                cur = sum(1 for _, rr in sub40_df.iterrows() if ("cell5_react6_sub40", "qwen/qwen3.8-27b", rr["window_id"]) in rows_by_key)
                msg = f"cell5_react6_sub40 | qwen/qwen3.8-27b halted on quota at {cur}/{n_sub}: {qe}"
                print(f"    [QUOTA HALT] {msg}")
                quota_notes.append(msg)
                break

    # Export deliverables
    print("[6/6] Exporting real_grid_per_incident.csv and real_grid_summary_t6.csv...")
    df_per_inc = pd.DataFrame(list(rows_by_key.values()))
    df_per_inc.to_csv(OUT / "real_grid_per_incident.csv", index=False)

    df_sum = build_summary_t6(df_per_inc)
    df_sum.to_csv(OUT / "real_grid_summary_t6.csv", index=False)

    print("=" * 95)
    print("REAL GRID SUMMARY (Table T6):")
    if not df_sum.empty:
        cols = ["cell_id", "model", "n_eval", "malicious_recall", "benign_fer", "accuracy", "technique_f1", "mitigation_ndcg3", "latency_ms", "p_holm_vs_local", "p_holm_vs_siem"]
        print(df_sum[cols].to_string(index=False))
    print("=" * 95)
    if quota_notes:
        print("QUOTA NOTES:")
        for qn in quota_notes:
            print(" -", qn)
    else:
        print("[SUCCESS] Full Real Grid Execution Complete!")


if __name__ == "__main__":
    main()
