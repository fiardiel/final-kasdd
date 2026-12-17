"""Fetch each training entity's real Wikidata properties once and cache them.

Only rows with missing values need this. Uses the wbgetentities API (the
entity's statement properties), the same set the original SPARQL query returned. The cache makes the evaluation repeatable
offline. Note: Wikidata changes over time, so today's answers can differ from 2024's.
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / "wikidata_properties.json"
API = "https://www.wikidata.org/w/api.php"
HEADERS = {"User-Agent": "final-kasdd-rebuild/1.0 (student research script)"}


def _get(params: dict) -> dict:
    """GET the Wikidata API, waiting and retrying when it asks us to slow down."""
    for attempt in range(6):
        r = requests.get(API, params=params, headers=HEADERS, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(int(r.headers.get("Retry-After", 0)) or 10 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Wikidata kept failing for {params.get('ids', '')[:40]}...")


def properties(qids: list[str]) -> dict[str, list[str]]:
    """Property ids that each entity has a statement for (same set the 2024 SPARQL query returned)."""
    data = _get({"action": "wbgetentities", "ids": "|".join(qids), "props": "claims", "format": "json"})
    return {q: sorted(e.get("claims", {})) for q, e in data["entities"].items()}


def property_labels(pids: list[str]) -> dict[str, str]:
    """English names of property ids, e.g. P238 -> 'IATA airport code'."""
    out = {}
    for i in range(0, len(pids), 50):
        params = {"action": "wbgetentities", "ids": "|".join(pids[i : i + 50]), "props": "labels",
                  "languages": "en", "format": "json"}
        for pid, e in _get(params)["entities"].items():
            out[pid] = e.get("labels", {}).get("en", {}).get("value", pid)
        time.sleep(2)
    return out


def main() -> None:
    train = pd.read_csv(ROOT / "train_20240405.csv")
    features = train.columns[3:-1]
    need = train[train[features].isna().any(axis=1)]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [q for q in (u.rsplit("/", 1)[-1] for u in need["uri"]) if q not in cache]
    for i in range(0, len(todo), 50):  # the API takes up to 50 ids per call
        cache.update(properties(todo[i : i + 50]))
        time.sleep(1)  # be polite to the public API
    CACHE.write_text(json.dumps(cache, indent=0, sort_keys=True))
    print(f"{len(need)} rows with missing values; {len(cache)} entities cached in {CACHE.name}")
    labels_file = CACHE.with_name("property_labels.json")
    if not labels_file.exists():
        labels_file.write_text(json.dumps(property_labels(list(features)), indent=0, sort_keys=True))
    print(f"property names in {labels_file.name}")


if __name__ == "__main__":
    main()
