"""Downloader and loader for Football-Data.co.uk Top-5 League historical CSVs."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

LEAGUES: Dict[str, str] = {
    "E0": "Premier League",
    "D1": "Bundesliga",
    "I1": "Serie A",
    "SP1": "La Liga",
    "F1": "Ligue 1",
}

DEFAULT_SEASONS: List[str] = ["2122", "2223", "2324", "2425", "2526"]

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"


def default_cache_dir() -> Path:
    """Return the default local cache directory for Football-Data CSVs."""
    return Path(__file__).resolve().parents[3] / "data" / "football_data"


def download_all_seasons(
    seasons: Sequence[str] = DEFAULT_SEASONS,
    leagues: Sequence[str] = tuple(LEAGUES.keys()),
    cache_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Path]:
    """Download and cache CSV files from football-data.co.uk (0 Odds API credits)."""
    root = cache_dir or default_cache_dir()
    downloaded: Dict[str, Path] = {}
    for season in seasons:
        season_dir = root / season
        season_dir.mkdir(parents=True, exist_ok=True)
        for league in leagues:
            dest = season_dir / f"{league}.csv"
            key = f"{season}/{league}"
            if dest.exists() and dest.stat().st_size > 100 and not force:
                downloaded[key] = dest
                continue
            url = BASE_URL.format(season=season, league=league)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
            dest.write_bytes(raw)
            downloaded[key] = dest
            time.sleep(0.05)
    return downloaded


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse mixed DD/MM/YYYY and DD/MM/YY date strings cleanly."""
    parsed = pd.to_datetime(series, format="%d/%m/%Y", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(series.loc[missing], format="%d/%m/%y", errors="coerce")
    return parsed


def load_historical_matches(
    seasons: Sequence[str] = DEFAULT_SEASONS,
    leagues: Sequence[str] = tuple(LEAGUES.keys()),
    cache_dir: Optional[Path] = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """Load and standardize Top-5 League historical matches with Pinnacle closing odds."""
    root = cache_dir or default_cache_dir()
    if auto_download:
        download_all_seasons(seasons=seasons, leagues=leagues, cache_dir=root)

    frames: List[pd.DataFrame] = []
    for season in seasons:
        for league in leagues:
            path = root / season / f"{league}.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path, encoding="utf-8-sig", on_bad_lines="skip")
            if "HomeTeam" not in df.columns or "FTHG" not in df.columns:
                continue
            df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "Date"]).copy()
            df["season"] = season
            df["league"] = league
            df["date"] = _parse_dates(df["Date"])
            df = df.dropna(subset=["date"])

            # Prefer Pinnacle closing odds; fallback to Pinnacle opening odds if closing missing.
            for tgt, close_col, open_col in [
                ("pin_h", "PSCH", "PSH"),
                ("pin_d", "PSCD", "PSD"),
                ("pin_a", "PSCA", "PSA"),
                ("pin_over25", "PC>2.5", "P>2.5"),
                ("pin_under25", "PC<2.5", "P<2.5"),
                ("pin_ah_line", "AHCh", "AHh"),
                ("pin_ah_h", "PCAHH", "PAHH"),
                ("pin_ah_a", "PCAHA", "PAHA"),
            ]:
                close_vals = pd.to_numeric(df[close_col], errors="coerce") if close_col in df.columns else pd.Series(np.nan, index=df.index)
                open_vals = pd.to_numeric(df[open_col], errors="coerce") if open_col in df.columns else pd.Series(np.nan, index=df.index)
                df[tgt] = close_vals.combine_first(open_vals)

            for num_col in ["FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC"]:
                if num_col in df.columns:
                    df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
                else:
                    df[num_col] = np.nan

            keep = [
                "season", "league", "date", "HomeTeam", "AwayTeam",
                "FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC",
                "pin_h", "pin_d", "pin_a", "pin_over25", "pin_under25",
                "pin_ah_line", "pin_ah_h", "pin_ah_a",
            ]
            frames.append(df[keep])

    if not frames:
        raise RuntimeError("No historical CSV files loaded.")

    out = pd.concat(frames, ignore_index=True)
    out = out.rename(columns={
        "HomeTeam": "home_team",
        "AwayTeam": "away_team",
        "FTHG": "hg",
        "FTAG": "ag",
        "HS": "hs",
        "AS": "as_",
        "HST": "hst",
        "AST": "ast",
        "HC": "hc",
        "AC": "ac",
    })
    out["hg"] = out["hg"].astype(int)
    out["ag"] = out["ag"].astype(int)
    # Require valid Pinnacle 1X2 odds (> 1.01)
    valid_pin = (out["pin_h"] > 1.01) & (out["pin_d"] > 1.01) & (out["pin_a"] > 1.01)
    out = out.loc[valid_pin].sort_values(["date", "league", "home_team"]).reset_index(drop=True)
    return out
