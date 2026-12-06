"""Data Prep Agent implementation.

Orchestrates raw market quote ingestion, strict validation, two-leg pairing,
deduplication, shallow AH tagging, and conversion into CleansedMatchMarket objects.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from beidan.common.types import (
    CleansedMatchMarket,
    ErrorCode,
    MarketValidationError,
    QuoteLeg,
    RejectionReport,
)
from beidan.data_prep.validator import (
    devig_proportional,
    pair_and_validate_ah_market,
    pair_and_validate_ou_market,
    parse_utc_datetime,
    validate_btts_outcomes,
    validate_eu_outcomes,
    validate_freshness,
    validate_pre_kickoff,
    validate_required_markets,
    validate_target_bookmaker,
)


class DataPrepAgent:
    """Agent responsible for ingesting, validating, and cleansing market odds."""

    def __init__(
        self,
        target_bookmaker: str = "pinnacle",
        freshness_window: Tuple[float, float] = (-2.0, 900.0),
        official_context: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> None:
        self.target_bookmaker = target_bookmaker
        self.min_age_seconds, self.max_age_seconds = freshness_window
        # Map of (home_team, away_team) or event_id -> {"home_zh": ..., "away_zh": ...}
        self.official_context = official_context or {}

    def process_event(
        self,
        event_data: Dict[str, Any],
        received_at: Optional[Union[datetime, str]] = None,
        raise_on_error: bool = False,
        home_zh: str = "",
        away_zh: str = "",
    ) -> Union[CleansedMatchMarket, RejectionReport]:
        """Ingest and validate an event dictionary.

        If raise_on_error is True, raises MarketValidationError on invalid inputs.
        If raise_on_error is False, returns a structured RejectionReport on failure.
        """
        if not isinstance(event_data, dict):
            if raise_on_error:
                raise MarketValidationError(
                    ErrorCode.INVALID_INPUT,
                    f"Event payload must be a dict, got {type(event_data).__name__}",
                )
            return RejectionReport(
                event_id="",
                code=ErrorCode.INVALID_INPUT.value,
                message=f"Event payload must be a dict, got {type(event_data).__name__}",
                status="REJECTED",
                eligible_for_fitting=False,
            )

        event_id = str(event_data.get("id") or event_data.get("event_id") or "")
        try:
            return self._cleanse_event_internal(
                event_data=event_data,
                received_at=received_at,
                event_id=event_id,
                home_zh=home_zh,
                away_zh=away_zh,
            )
        except MarketValidationError as exc:
            if raise_on_error:
                raise
            return exc.to_report(event_id=event_id)
        except Exception as exc:
            if raise_on_error:
                raise MarketValidationError(
                    ErrorCode.INVALID_INPUT,
                    f"Unexpected error processing event {event_id}: {exc}",
                    details={"error": str(exc)},
                    event_id=event_id,
                ) from exc
            return RejectionReport(
                event_id=event_id,
                code=ErrorCode.INVALID_INPUT.value,
                message=f"Unexpected error: {exc}",
                details={"error": str(exc)},
                status="REJECTED",
                eligible_for_fitting=False,
            )

    def cleanse_event(
        self,
        event_data: Dict[str, Any],
        received_at: Optional[Union[datetime, str]] = None,
        home_zh: str = "",
        away_zh: str = "",
    ) -> CleansedMatchMarket:
        """Cleanse an event, raising MarketValidationError if validation fails."""
        res = self.process_event(
            event_data=event_data,
            received_at=received_at,
            raise_on_error=True,
            home_zh=home_zh,
            away_zh=away_zh,
        )
        assert isinstance(res, CleansedMatchMarket)
        return res

    def _cleanse_event_internal(
        self,
        event_data: Dict[str, Any],
        received_at: Optional[Union[datetime, str]],
        event_id: str,
        home_zh: str = "",
        away_zh: str = "",
    ) -> CleansedMatchMarket:
        """Internal execution of all cleansing steps."""
        if not isinstance(event_data, dict):
            raise MarketValidationError(
                ErrorCode.INVALID_INPUT,
                f"Event payload must be a dict, got {type(event_data).__name__}",
                event_id=event_id,
            )

        home_team = event_data.get("home_team")
        away_team = event_data.get("away_team")
        if not home_team or not away_team:
            raise MarketValidationError(
                ErrorCode.INVALID_INPUT,
                f"Event payload missing home_team or away_team: home={home_team!r}, away={away_team!r}",
                event_id=event_id,
            )

        commence_raw = event_data.get("commence_time") or event_data.get("kickoff_time")
        if not commence_raw:
            raise MarketValidationError(
                ErrorCode.INVALID_TIMESTAMP,
                "Event payload missing kickoff/commence_time",
                event_id=event_id,
            )
        kickoff_time = parse_utc_datetime(commence_raw, "commence_time")

        if received_at is None:
            # Default to UTC now if not provided
            received_dt = datetime.now(timezone.utc)
        else:
            received_dt = parse_utc_datetime(received_at, "received_at")

        # Invariant DP-TIME-3: received_at < kickoff_time
        if received_dt >= kickoff_time:
            raise MarketValidationError(
                ErrorCode.POST_KICKOFF_RECEIPT,
                f"Payload received at or after kickoff ({received_dt.isoformat()} >= {kickoff_time.isoformat()})",
                details={
                    "received_at": received_dt.isoformat(),
                    "kickoff_time": kickoff_time.isoformat(),
                },
                event_id=event_id,
            )

        # 1. Target Bookmaker Check
        bookmaker_obj = validate_target_bookmaker(
            event_data.get("bookmakers"),
            target_key=self.target_bookmaker,
            event_id=event_id,
        )

        # 2. Required Market Completeness Check
        market_groups = validate_required_markets(
            bookmaker_obj.get("markets"),
            event_id=event_id,
        )

        all_timestamps: List[datetime] = []

        # 3. European 1X2 (h2h) Market
        eu_market = market_groups["h2h"][0]
        eu_updated = parse_utc_datetime(eu_market.get("last_update"), "h2h.last_update")
        validate_pre_kickoff(received_dt, eu_updated, kickoff_time, event_id=event_id)
        eu_age = validate_freshness(
            received_dt,
            eu_updated,
            self.min_age_seconds,
            self.max_age_seconds,
            event_id=event_id,
            market_key="h2h",
        )
        all_timestamps.append(eu_updated)

        eu_outcomes = validate_eu_outcomes(
            eu_market.get("outcomes"),
            home_team=home_team,
            away_team=away_team,
            event_id=event_id,
        )
        eu_odds = [
            float(eu_outcomes[home_team]["price"]),
            float(eu_outcomes["Draw"]["price"]),
            float(eu_outcomes[away_team]["price"]),
        ]
        eu_devig = devig_proportional(eu_odds)

        h2h_quotes = (
            QuoteLeg(
                outcome=home_team,
                price=eu_odds[0],
                implied_prob=eu_devig[0],
                market_key="h2h",
                source_market="h2h",
                last_update=eu_updated,
                age_seconds=eu_age,
                is_shallow=False,
            ),
            QuoteLeg(
                outcome="Draw",
                price=eu_odds[1],
                implied_prob=eu_devig[1],
                market_key="h2h",
                source_market="h2h",
                last_update=eu_updated,
                age_seconds=eu_age,
                is_shallow=False,
            ),
            QuoteLeg(
                outcome=away_team,
                price=eu_odds[2],
                implied_prob=eu_devig[2],
                market_key="h2h",
                source_market="h2h",
                last_update=eu_updated,
                age_seconds=eu_age,
                is_shallow=False,
            ),
        )

        # 4. BTTS Market
        btts_market = market_groups["btts"][0]
        btts_updated = parse_utc_datetime(btts_market.get("last_update"), "btts.last_update")
        validate_pre_kickoff(received_dt, btts_updated, kickoff_time, event_id=event_id)
        btts_age = validate_freshness(
            received_dt,
            btts_updated,
            self.min_age_seconds,
            self.max_age_seconds,
            event_id=event_id,
            market_key="btts",
        )
        all_timestamps.append(btts_updated)

        btts_outcomes = validate_btts_outcomes(btts_market.get("outcomes"), event_id=event_id)
        btts_odds = [
            float(btts_outcomes["Yes"]["price"]),
            float(btts_outcomes["No"]["price"]),
        ]
        btts_devig = devig_proportional(btts_odds)

        btts_quotes = (
            QuoteLeg(
                outcome="Yes",
                price=btts_odds[0],
                implied_prob=btts_devig[0],
                market_key="btts",
                source_market="btts",
                last_update=btts_updated,
                age_seconds=btts_age,
                is_shallow=False,
            ),
            QuoteLeg(
                outcome="No",
                price=btts_odds[1],
                implied_prob=btts_devig[1],
                market_key="btts",
                source_market="btts",
                last_update=btts_updated,
                age_seconds=btts_age,
                is_shallow=False,
            ),
        )

        # 5. Asian Handicap (AH) Markets & Deduplication
        # Candidate format: line -> (last_update, age_seconds, home_leg_dict, away_leg_dict, source_market)
        ah_candidates: Dict[float, Tuple[datetime, float, Dict[str, Any], Dict[str, Any], str]] = {}
        for m_key in ("spreads", "alternate_spreads"):
            for m in market_groups.get(m_key, []):
                m_updated = parse_utc_datetime(m.get("last_update"), f"{m_key}.last_update")
                validate_pre_kickoff(received_dt, m_updated, kickoff_time, event_id=event_id)
                m_age = validate_freshness(
                    received_dt,
                    m_updated,
                    self.min_age_seconds,
                    self.max_age_seconds,
                    event_id=event_id,
                    market_key=m_key,
                )
                all_timestamps.append(m_updated)

                paired = pair_and_validate_ah_market(m, home_team, away_team, event_id=event_id)
                for line, (home_leg, away_leg) in paired.items():
                    if line not in ah_candidates:
                        ah_candidates[line] = (m_updated, m_age, home_leg, away_leg, m_key)
                    else:
                        existing_updated = ah_candidates[line][0]
                        existing_source = ah_candidates[line][4]
                        # Rule DP-LINE-8: Retain strictly newer timestamp.
                        # If tie, retain main market 'spreads'.
                        if m_updated > existing_updated:
                            ah_candidates[line] = (m_updated, m_age, home_leg, away_leg, m_key)
                        elif m_updated == existing_updated:
                            if m_key == "spreads" and existing_source != "spreads":
                                ah_candidates[line] = (m_updated, m_age, home_leg, away_leg, m_key)

        spread_quotes_list: List[QuoteLeg] = []
        for line in sorted(ah_candidates.keys()):
            m_updated, m_age, h_leg, a_leg, src = ah_candidates[line]
            is_shallow = abs(line) <= 0.5
            p_home = float(h_leg["price"])
            p_away = float(a_leg["price"])
            probs = devig_proportional([p_home, p_away])

            spread_quotes_list.append(
                QuoteLeg(
                    outcome=home_team,
                    price=p_home,
                    point=line,
                    implied_prob=probs[0],
                    is_shallow=is_shallow,
                    market_key="spreads",
                    source_market=src,
                    last_update=m_updated,
                    age_seconds=m_age,
                )
            )
            spread_quotes_list.append(
                QuoteLeg(
                    outcome=away_team,
                    price=p_away,
                    point=-line if line != 0.0 else 0.0,
                    implied_prob=probs[1],
                    is_shallow=is_shallow,
                    market_key="spreads",
                    source_market=src,
                    last_update=m_updated,
                    age_seconds=m_age,
                )
            )

        # 6. Over/Under (OU) Markets & Deduplication
        ou_candidates: Dict[float, Tuple[datetime, float, Dict[str, Any], Dict[str, Any], str]] = {}
        for m_key in ("totals", "alternate_totals"):
            for m in market_groups.get(m_key, []):
                m_updated = parse_utc_datetime(m.get("last_update"), f"{m_key}.last_update")
                validate_pre_kickoff(received_dt, m_updated, kickoff_time, event_id=event_id)
                m_age = validate_freshness(
                    received_dt,
                    m_updated,
                    self.min_age_seconds,
                    self.max_age_seconds,
                    event_id=event_id,
                    market_key=m_key,
                )
                all_timestamps.append(m_updated)

                paired = pair_and_validate_ou_market(m, event_id=event_id)
                for line, (over_leg, under_leg) in paired.items():
                    if line not in ou_candidates:
                        ou_candidates[line] = (m_updated, m_age, over_leg, under_leg, m_key)
                    else:
                        existing_updated = ou_candidates[line][0]
                        existing_source = ou_candidates[line][4]
                        if m_updated > existing_updated:
                            ou_candidates[line] = (m_updated, m_age, over_leg, under_leg, m_key)
                        elif m_updated == existing_updated:
                            if m_key == "totals" and existing_source != "totals":
                                ou_candidates[line] = (m_updated, m_age, over_leg, under_leg, m_key)

        total_quotes_list: List[QuoteLeg] = []
        for line in sorted(ou_candidates.keys()):
            m_updated, m_age, o_leg, u_leg, src = ou_candidates[line]
            p_over = float(o_leg["price"])
            p_under = float(u_leg["price"])
            probs = devig_proportional([p_over, p_under])

            total_quotes_list.append(
                QuoteLeg(
                    outcome="Over",
                    price=p_over,
                    point=line,
                    implied_prob=probs[0],
                    is_shallow=False,
                    market_key="totals",
                    source_market=src,
                    last_update=m_updated,
                    age_seconds=m_age,
                )
            )
            total_quotes_list.append(
                QuoteLeg(
                    outcome="Under",
                    price=p_under,
                    point=line,
                    implied_prob=probs[1],
                    is_shallow=False,
                    market_key="totals",
                    source_market=src,
                    last_update=m_updated,
                    age_seconds=m_age,
                )
            )

        # 7. Aggregate market updated timestamp and raw hash
        latest_update = max(all_timestamps) if all_timestamps else eu_updated
        agg_age = (received_dt - latest_update).total_seconds()

        # Deterministic SHA-256 hash of bookmaker raw data
        raw_bytes = json.dumps(bookmaker_obj, sort_keys=True).encode("utf-8")
        raw_hash = hashlib.sha256(raw_bytes).hexdigest()

        # Contextual Chinese team names
        final_home_zh = home_zh
        final_away_zh = away_zh
        if not final_home_zh or not final_away_zh:
            match_ctx = self.official_context.get(event_id) or self.official_context.get(f"{home_team}:{away_team}")
            if match_ctx:
                final_home_zh = match_ctx.get("home_zh", final_home_zh)
                final_away_zh = match_ctx.get("away_zh", final_away_zh)

        return CleansedMatchMarket(
            event_id=event_id,
            home_team=home_team,
            away_team=away_team,
            home_zh=final_home_zh,
            away_zh=final_away_zh,
            sport_key=str(event_data.get("sport_key") or "soccer_uefa_nations_league"),
            kickoff_time=kickoff_time,
            received_at=received_dt,
            market_updated_at=latest_update,
            age_seconds=agg_age,
            bookmaker=self.target_bookmaker,
            raw_hash=raw_hash,
            h2h_quotes=h2h_quotes,
            spread_quotes=tuple(spread_quotes_list),
            total_quotes=tuple(total_quotes_list),
            btts_quotes=btts_quotes,
        )

    def process_file(
        self,
        quote_file_path: Union[str, Path],
        meta_file_path: Optional[Union[str, Path]] = None,
        raise_on_error: bool = False,
    ) -> Union[CleansedMatchMarket, RejectionReport]:
        """Ingest a quotes JSON file and its companion .meta.json file."""
        q_path = Path(quote_file_path)
        with open(q_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        received_at: Optional[str] = None
        # Try finding companion meta file
        m_path = Path(meta_file_path) if meta_file_path else q_path.with_suffix(".meta.json")
        if m_path.is_file():
            try:
                with open(m_path, "r", encoding="utf-8") as mf:
                    meta_data = json.load(mf)
                received_at = meta_data.get("received_at_utc")
            except Exception:
                pass

        # Also search for official_context in parent/batch dir
        official_ctx = self._load_nearby_official_context(q_path)
        event_id = data.get("id", "")
        home_zh = ""
        away_zh = ""
        if event_id in official_ctx:
            home_zh = official_ctx[event_id].get("home_zh", "")
            away_zh = official_ctx[event_id].get("away_zh", "")

        return self.process_event(
            event_data=data,
            received_at=received_at,
            raise_on_error=raise_on_error,
            home_zh=home_zh,
            away_zh=away_zh,
        )

    def _load_nearby_official_context(self, path: Path) -> Dict[str, Dict[str, str]]:
        """Load official_context.json if present in nearby directory."""
        candidates = [
            path.parent / "official_context.json",
            path.parent.parent / "official_context.json",
        ]
        for c in candidates:
            if c.is_file():
                try:
                    with open(c, "r", encoding="utf-8") as f:
                        doc = json.load(f)
                    matches = doc.get("matches", [])
                    res = {}
                    for m in matches:
                        # Index by (home, away)
                        key = f"{m.get('home')}:{m.get('away')}"
                        res[key] = m
                        if "id" in m:
                            res[m["id"]] = m
                    return res
                except Exception:
                    pass
        return {}

    def process_batch(
        self,
        batch_dir: Union[str, Path],
        raise_on_error: bool = False,
    ) -> Dict[str, Any]:
        """Ingest an entire historical batch directory."""
        b_path = Path(batch_dir)
        raw_dir = b_path / "raw" if (b_path / "raw").is_dir() else b_path

        # Load events.json if present to map event_id to names
        events_file = raw_dir / "events.json"
        events_map: Dict[str, Dict[str, Any]] = {}
        if events_file.is_file():
            try:
                with open(events_file, "r", encoding="utf-8") as ef:
                    for ev in json.load(ef):
                        events_map[ev["id"]] = ev
            except Exception:
                pass

        # Load official_context.json
        ctx_file = b_path / "official_context.json"
        if ctx_file.is_file():
            try:
                with open(ctx_file, "r", encoding="utf-8") as cf:
                    for m in json.load(cf).get("matches", []):
                        self.official_context[f"{m.get('home')}:{m.get('away')}"] = m
            except Exception:
                pass

        quote_files = sorted(
            [p for p in raw_dir.glob("quotes_*.json") if not p.name.endswith(".meta.json")]
        )

        valid_list: List[CleansedMatchMarket] = []
        rejected_list: List[RejectionReport] = []

        for qf in quote_files:
            meta_file = qf.with_suffix(".meta.json")
            res = self.process_file(
                quote_file_path=qf,
                meta_file_path=meta_file if meta_file.is_file() else None,
                raise_on_error=raise_on_error,
            )
            if isinstance(res, CleansedMatchMarket):
                valid_list.append(res)
            else:
                rejected_list.append(res)

        return {
            "valid": valid_list,
            "rejected": rejected_list,
            "total_count": len(quote_files),
            "valid_count": len(valid_list),
            "rejected_count": len(rejected_list),
            "interception_rate": len(rejected_list) / len(quote_files) if quote_files else 0.0,
        }
