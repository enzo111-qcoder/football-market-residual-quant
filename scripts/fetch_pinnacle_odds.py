"""Low-credit Pinnacle odds fetcher using macOS Keychain.

Reads The Odds API key strictly from macOS Keychain
(service='local.football-research.the-odds-api', account='default'),
never prints or persists credentials, and only requests Pinnacle's 6 core
markets (h2h, spreads, alternate_spreads, totals, alternate_totals, btts).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

KEYCHAIN_SERVICE = "local.football-research.the-odds-api"
KEYCHAIN_ACCOUNT = "default"
BASE_URL = "https://api.the-odds-api.com/v4"
MARKETS = "h2h,spreads,alternate_spreads,totals,alternate_totals,btts"
MARKETS_COUNT = 6


def _read_api_key() -> str:
    env_key = os.environ.get("THE_ODDS_API_KEY", "").strip()
    if env_key:
        return env_key
    proc = subprocess.run(
        [
            "security",
            "find-generic-password",
            "-s",
            KEYCHAIN_SERVICE,
            "-a",
            KEYCHAIN_ACCOUNT,
            "-w",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(
            "API key not found. Set THE_ODDS_API_KEY environment variable or store it in macOS Keychain."
        )
    return proc.stdout.strip()


def _http_get_json(url: str, api_key: str) -> Tuple[Any, Dict[str, str], bytes]:
    req = urllib.request.Request(
        url,
        headers={
            "x-api-key": api_key,
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read()
            headers = {k.lower(): v for k, v in resp.headers.items()}
            return json.loads(raw.decode("utf-8")), headers, raw
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from The Odds API: {body[:300]}") from None


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-credit Pinnacle odds fetcher")
    parser.add_argument("--sport", default="soccer_uefa_nations_league")
    parser.add_argument("--from-utc", required=True, help="ISO UTC start, e.g. 2026-11-17T16:00:00Z")
    parser.add_argument("--to-utc", required=True, help="ISO UTC end, e.g. 2026-11-17T22:00:00Z")
    parser.add_argument("--output-dir", required=True, help="Batch directory to write raw/")
    parser.add_argument("--max-credits", type=int, default=72)
    parser.add_argument("--event-ids", default="", help="Optional comma-separated event IDs to filter")
    parser.add_argument("--start-index", type=int, default=1, help="Starting quotes_XX index for multi-league batches")
    parser.add_argument("--dry-run", action="store_true", help="Only list events (0 credits)")
    args = parser.parse_args()

    api_key = _read_api_key()

    events_qs = urllib.parse.urlencode(
        {
            "commenceTimeFrom": args.from_utc,
            "commenceTimeTo": args.to_utc,
            "dateFormat": "iso",
        }
    )
    events_url = f"{BASE_URL}/sports/{args.sport}/events?{events_qs}"
    events, ev_headers, _ = _http_get_json(events_url, api_key)

    if not isinstance(events, list):
        raise RuntimeError(f"Unexpected events payload type: {type(events).__name__}")

    if args.event_ids.strip():
        wanted = {x.strip() for x in args.event_ids.split(",") if x.strip()}
        events = [ev for ev in events if ev.get("id") in wanted]

    est_credits = len(events) * MARKETS_COUNT
    print(
        f"DISCOVERED_EVENTS={len(events)} EST_CREDITS={est_credits} "
        f"REMAINING_BEFORE={ev_headers.get('x-requests-remaining', 'unknown')}"
    )
    for idx, ev in enumerate(events, 1):
        print(f"  [{idx}] {ev.get('id')} | {ev.get('commence_time')} | {ev.get('home_team')} vs {ev.get('away_team')}")

    if args.dry_run or not events:
        return

    if est_credits > args.max_credits:
        raise RuntimeError(
            f"Estimated credits ({est_credits}) exceeds --max-credits ({args.max_credits}); aborting."
        )

    out_dir = Path(args.output_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "events.json").write_text(
        json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    last_headers: Dict[str, str] = {}
    for offset, ev in enumerate(events):
        idx = args.start_index + offset
        eid = ev["id"]
        odds_qs = urllib.parse.urlencode(
            {
                "bookmakers": "pinnacle",
                "markets": MARKETS,
                "oddsFormat": "decimal",
                "dateFormat": "iso",
            }
        )
        odds_url = f"{BASE_URL}/sports/{args.sport}/events/{eid}/odds?{odds_qs}"
        started = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        payload, headers, raw_bytes = _http_get_json(odds_url, api_key)
        received = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        last_headers = headers

        q_path = raw_dir / f"quotes_{idx:02d}.json"
        m_path = raw_dir / f"quotes_{idx:02d}.meta.json"
        q_path.write_bytes(raw_bytes)
        meta = {
            "authentication": "private x-api-key header",
            "capture_started_utc": started,
            "credentials_persisted": False,
            "estimated_max_credits": MARKETS_COUNT,
            "http_status": 200,
            "received_at_utc": received,
            "redirects_allowed": False,
            "request_index": idx,
            "request_url_without_credentials": odds_url,
            "response_bytes": len(raw_bytes),
            "response_metadata": {
                "date": headers.get("date", ""),
                "x-requests-last": headers.get("x-requests-last", ""),
                "x-requests-remaining": headers.get("x-requests-remaining", ""),
                "x-requests-used": headers.get("x-requests-used", ""),
            },
            "response_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "success": True,
        }
        m_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"FETCH_COMPLETE count={len(events)} "
        f"x-requests-last={last_headers.get('x-requests-last')} "
        f"x-requests-used={last_headers.get('x-requests-used')} "
        f"x-requests-remaining={last_headers.get('x-requests-remaining')}"
    )


if __name__ == "__main__":
    main()
