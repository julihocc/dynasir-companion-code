#!/usr/bin/env python
"""Download and freeze the United States WHO FluNet records (second pathogen of #13).

This is the only script that touches the network for the influenza dataset.
It queries the public WHO FluMart OData API for every FluNet record of the
United States, writes the records unchanged to
``src/data/frozen/flunet_usa_raw.csv`` (one row per ISO week and origin
source, sorted by week start and origin source, columns in the order the API
returns them), and records the query, the retrieval time, and SHA-256 digests
of both the raw API response and the frozen CSV in
``src/data/frozen/flunet_provenance_manifest.json``.

Evaluation never calls this script: ``frozen_flunet_loader`` reads the frozen
CSV offline and verifies it against the manifest. Rerunning this script later
downloads a newer snapshot (FluNet back-fills recent weeks), which changes the
digests and therefore fails the integrity check until the manifest is
deliberately committed again.

Usage: ``python src/scripts/flunet_snapshot.py`` from the repository root.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from frozen_flunet_loader import (  # noqa: E402
    API_BASE_URL,
    API_ENTITY,
    COUNTRY_FILTER,
    FROZEN_CSV_NAME,
    FROZEN_DIR,
    MANIFEST_PATH,
    SERIES_DEFINITION,
    sha256_file,
)


def build_query_url() -> str:
    query = urllib.parse.urlencode(
        {"$filter": COUNTRY_FILTER, "$format": "json"}, quote_via=urllib.parse.quote
    )
    return f"{API_BASE_URL}/{API_ENTITY}?{query}"


def _cell(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def records_to_csv(records: list[dict[str, object]]) -> tuple[str, list[str]]:
    """Serialize API records to CSV text with a stable row and column order."""
    if not records:
        raise RuntimeError("The FluNet query returned no records")
    columns = list(records[0].keys())
    for rec in records:
        if list(rec.keys()) != columns:
            raise RuntimeError("FluNet records do not share one column order")
    ordered = sorted(
        records, key=lambda r: (str(r["ISO_WEEKSTARTDATE"]), str(r["ORIGIN_SOURCE"]))
    )
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for rec in ordered:
        writer.writerow([_cell(rec[c]) for c in columns])
    return buf.getvalue(), columns


def main() -> None:
    url = build_query_url()
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        payload = resp.read()
        headers = {k: v for k, v in resp.headers.items() if k in ("Date", "Content-Type", "ETag", "Last-Modified")}
    retrieved = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = json.loads(payload.decode("utf-8"))
    if "@odata.nextLink" in body:
        raise RuntimeError("The FluNet response is paged; the snapshot would be incomplete")
    records = body["value"]
    csv_text, columns = records_to_csv(records)

    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = FROZEN_DIR / FROZEN_CSV_NAME
    csv_path.write_text(csv_text, encoding="utf-8")
    weeks = sorted({str(r["ISO_WEEKSTARTDATE"]) for r in records})
    manifest = {
        "schema_version": "1.0",
        "source": "WHO FluNet (Global Influenza Surveillance and Response System), FluMart OData API",
        "source_url": url,
        "api_entity": f"FLUMART/{API_ENTITY}",
        "api_filter": COUNTRY_FILTER,
        "retrieved_at_utc": retrieved,
        "http_headers": headers,
        "upstream_bytes": len(payload),
        "upstream_sha256": hashlib.sha256(payload).hexdigest(),
        "upstream_records": len(records),
        "files": {
            FROZEN_CSV_NAME: {
                "description": (
                    "Every WHO FluNet record of the United States as returned by the API: one row "
                    "per ISO week and origin source (NOTDEFINED until the week starting 2015-09-28, "
                    "then SENTINEL and NONSENTINEL), sorted by ISO_WEEKSTARTDATE and ORIGIN_SOURCE."
                ),
                "sha256": sha256_file(csv_path),
                "bytes": csv_path.stat().st_size,
                "rows": len(records),
                "columns": columns,
                "first_week_start": weeks[0],
                "last_week_start": weeks[-1],
            }
        },
        "series_definition": SERIES_DEFINITION,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[OK] {len(records)} records, {weeks[0]} to {weeks[-1]}")
    print(f"[OK] Saved {csv_path} (sha256 {manifest['files'][FROZEN_CSV_NAME]['sha256']})")
    print(f"[OK] Saved {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
