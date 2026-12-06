"""Historical 90-minute official scoreline backfill evaluation engine.

Evaluates BeiDan betting recommendations against ground truth scorelines:
- Computes Top-1 (single modal pick) and Top-2 (dual hedging coverage) hit rates.
- Evaluates across all 4 core plays: 41 (胜平负), 42 (上下盘单双), 43 (总进球数), 45 (单场比分).
- Generates structured hit rates, coverage rates, and evaluation reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from beidan.common.types import (
    BeiDanRecommendationReport,
    CleansedMatchMarket,
)
from beidan.betting_rec.mapper import (
    map_scoreline_to_bf,
    map_scoreline_to_spf,
    map_scoreline_to_sxds,
    map_total_goals_to_jqs,
)


def _find_repo_root() -> Path:
    """Locate repository root directory."""
    current = Path(__file__).resolve().parent
    for _ in range(5):
        if (current / "data").is_dir() and (current / "src").is_dir():
            return current
        current = current.parent
    return Path(__file__).resolve().parents[3]


def load_backfill_truth(
    truth_file: Optional[Union[str, Path]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Load 90-minute official results from backfill_results.json.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        Mapping from event_id to actual scoreline dictionary.
    """
    if truth_file is None:
        root = _find_repo_root()
        path = root / "data" / "backfill_truth" / "backfill_results.json"
    else:
        path = Path(truth_file)

    if not path.exists():
        raise FileNotFoundError(f"Backfill truth file not found at: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    matches = data.get("matches", [])
    truth_map: Dict[str, Dict[str, Any]] = {}
    for m in matches:
        eid = m.get("event_id")
        if eid:
            truth_map[eid] = m.get("actual", {})
    return truth_map


def _extract_truth_targets(truth: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize ground truth dictionary into canonical target outcomes."""
    home: Optional[int] = truth.get("home")
    away: Optional[int] = truth.get("away")
    score: Optional[str] = truth.get("score")

    if home is None or away is None:
        if score and ":" in score:
            parts = score.split(":")
            home = int(parts[0])
            away = int(parts[1])

    # 1. SPF target
    if "spf" in truth:
        spf_target = str(truth["spf"])
    elif "HDA" in truth:
        hda_map = {"H": "3", "D": "1", "A": "0"}
        spf_target = hda_map.get(str(truth["HDA"]), "")
    elif home is not None and away is not None:
        spf_target = map_scoreline_to_spf(home, away)
    else:
        spf_target = ""

    # 2. Total goals & JQS target
    if "total" in truth:
        total_val = int(truth["total"])
    elif home is not None and away is not None:
        total_val = home + away
    else:
        total_val = None

    jqs_target = map_total_goals_to_jqs(total_val) if total_val is not None else ""

    # 3. SXDS target
    if home is not None and away is not None:
        sxds_target = map_scoreline_to_sxds(home, away)
    elif total_val is not None:
        if total_val >= 3:
            sxds_target = "上单" if (total_val % 2 == 1) else "上双"
        else:
            sxds_target = "下单" if (total_val % 2 == 1) else "下双"
    else:
        sxds_target = ""

    # 4. BF (Score) target
    if home is not None and away is not None:
        bf_target = map_scoreline_to_bf(home, away)
    else:
        bf_target = ""

    return {
        "home": home,
        "away": away,
        "score": score or (f"{home}:{away}" if (home is not None and away is not None) else ""),
        "spf": spf_target,
        "total": total_val,
        "jqs": jqs_target,
        "sxds": sxds_target,
        "bf": bf_target,
    }


def _extract_prediction_bundle(pred: Any) -> Dict[str, Any]:
    """Normalize a prediction item (dict or BeiDanRecommendationReport) into standardized keys."""
    if isinstance(pred, BeiDanRecommendationReport):
        res: Dict[str, Any] = {
            "event_id": pred.event_id,
            "match_name": pred.match_name,
        }
        for t in pred.tickets:
            if t.play_code == "41":
                if t.selection_type == "SINGLE":
                    res["top1_spf"] = t.selected_options[0]
                elif t.selection_type == "DUAL":
                    res["top2_spf"] = t.selected_options
            elif t.play_code == "42":
                if t.selection_type == "SINGLE":
                    res["top1_sxds"] = t.selected_options[0]
                elif t.selection_type == "DUAL":
                    res["top2_sxds"] = t.selected_options
            elif t.play_code == "43":
                if t.selection_type == "SINGLE":
                    res["top1_jqs"] = t.selected_options[0]
                    res["top1_total"] = int(t.selected_options[0].replace("+", ""))
                elif t.selection_type == "DUAL":
                    res["top2_jqs"] = t.selected_options
                    res["top2_total"] = [int(o.replace("+", "")) for o in t.selected_options]
            elif t.play_code == "45":
                if t.selection_type == "SINGLE":
                    res["top1_bf"] = t.selected_options[0]
                elif t.selection_type == "DUAL":
                    res["top2_bf"] = t.selected_options
        return res

    elif isinstance(pred, dict):
        bundle = dict(pred)
        # Normalize top1_total / top1_jqs
        if "top1_total" in bundle and "top1_jqs" not in bundle:
            bundle["top1_jqs"] = map_total_goals_to_jqs(int(bundle["top1_total"]))
        elif "top1_jqs" in bundle and "top1_total" not in bundle:
            try:
                bundle["top1_total"] = int(str(bundle["top1_jqs"]).replace("+", ""))
            except ValueError:
                pass
        return bundle

    raise TypeError(f"Unsupported prediction type: {type(pred).__name__}")


def evaluate_backfill_predictions(
    predictions: Sequence[Any],
    ground_truth: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluate predictions against ground truth scorelines.

    Parameters
    ----------
    predictions : Sequence[Any]
        List of prediction dictionaries or BeiDanRecommendationReport objects.
    ground_truth : Dict[str, Dict[str, Any]]
        Mapping from event_id to ground truth dictionary.

    Returns
    -------
    Dict[str, Any]
        Hit rates and performance metrics across Plays 41, 42, 43, 45.
    """
    total_matches = len(predictions)
    evaluated_count = 0

    hit_spf_top1 = 0
    hit_spf_top2 = 0
    count_spf_top1 = 0
    count_spf_top2 = 0

    hit_total_mode = 0
    count_total_mode = 0

    hit_jqs_top1 = 0
    hit_jqs_top2 = 0
    count_jqs_top1 = 0
    count_jqs_top2 = 0

    hit_sxds_top1 = 0
    hit_sxds_top2 = 0
    count_sxds_top1 = 0
    count_sxds_top2 = 0

    hit_bf_top1 = 0
    hit_bf_top2 = 0
    count_bf_top1 = 0
    count_bf_top2 = 0

    details: List[Dict[str, Any]] = []

    for pred_raw in predictions:
        pred = _extract_prediction_bundle(pred_raw)
        eid = pred.get("event_id")
        if not eid or eid not in ground_truth:
            continue

        evaluated_count += 1
        targets = _extract_truth_targets(ground_truth[eid])
        detail: Dict[str, Any] = {
            "event_id": eid,
            "actual_score": targets["score"],
            "actual_spf": targets["spf"],
            "actual_total": targets["total"],
            "actual_jqs": targets["jqs"],
            "actual_sxds": targets["sxds"],
            "actual_bf": targets["bf"],
        }

        # Play 41 (胜平负)
        if "top1_spf" in pred and targets["spf"]:
            count_spf_top1 += 1
            is_hit = str(pred["top1_spf"]) == targets["spf"]
            detail["spf_top1_pred"] = pred["top1_spf"]
            detail["spf_top1_hit"] = is_hit
            if is_hit:
                hit_spf_top1 += 1

        if "top2_spf" in pred and targets["spf"]:
            count_spf_top2 += 1
            top2_list = [str(o) for o in pred["top2_spf"]]
            is_hit = targets["spf"] in top2_list
            detail["spf_top2_pred"] = top2_list
            detail["spf_top2_hit"] = is_hit
            if is_hit:
                hit_spf_top2 += 1

        # Play 43 Total goals / JQS
        if "top1_total" in pred and targets["total"] is not None:
            count_total_mode += 1
            is_hit = int(pred["top1_total"]) == targets["total"]
            detail["total_mode_pred"] = pred["top1_total"]
            detail["total_mode_hit"] = is_hit
            if is_hit:
                hit_total_mode += 1

        if "top1_jqs" in pred and targets["jqs"]:
            count_jqs_top1 += 1
            is_hit = str(pred["top1_jqs"]) == targets["jqs"]
            detail["jqs_top1_pred"] = pred["top1_jqs"]
            detail["jqs_top1_hit"] = is_hit
            if is_hit:
                hit_jqs_top1 += 1

        if "top2_jqs" in pred and targets["jqs"]:
            count_jqs_top2 += 1
            top2_jqs = [str(o) for o in pred["top2_jqs"]]
            is_hit = targets["jqs"] in top2_jqs
            detail["top2_jqs_pred"] = top2_jqs
            detail["top2_jqs_hit"] = is_hit
            if is_hit:
                hit_jqs_top2 += 1

        # Play 42 (上下盘单双)
        if "top1_sxds" in pred and targets["sxds"]:
            count_sxds_top1 += 1
            is_hit = str(pred["top1_sxds"]) == targets["sxds"]
            detail["sxds_top1_pred"] = pred["top1_sxds"]
            detail["sxds_top1_hit"] = is_hit
            if is_hit:
                hit_sxds_top1 += 1

        if "top2_sxds" in pred and targets["sxds"]:
            count_sxds_top2 += 1
            top2_sxds = [str(o) for o in pred["top2_sxds"]]
            is_hit = targets["sxds"] in top2_sxds
            detail["sxds_top2_pred"] = top2_sxds
            detail["sxds_top2_hit"] = is_hit
            if is_hit:
                hit_sxds_top2 += 1

        # Play 45 (单场比分)
        if "top1_bf" in pred and targets["bf"]:
            count_bf_top1 += 1
            is_hit = str(pred["top1_bf"]) == targets["bf"]
            detail["bf_top1_pred"] = pred["top1_bf"]
            detail["bf_top1_hit"] = is_hit
            if is_hit:
                hit_bf_top1 += 1

        if "top2_bf" in pred and targets["bf"]:
            count_bf_top2 += 1
            top2_bf = [str(o) for o in pred["top2_bf"]]
            is_hit = targets["bf"] in top2_bf
            detail["bf_top2_pred"] = top2_bf
            detail["bf_top2_hit"] = is_hit
            if is_hit:
                hit_bf_top2 += 1

        details.append(detail)

    spf_top1_hit_rate = (hit_spf_top1 / count_spf_top1) if count_spf_top1 > 0 else 0.0
    spf_top2_hit_rate = (hit_spf_top2 / count_spf_top2) if count_spf_top2 > 0 else 0.0
    total_mode_hit_rate = (hit_total_mode / count_total_mode) if count_total_mode > 0 else 0.0
    jqs_top1_hit_rate = (hit_jqs_top1 / count_jqs_top1) if count_jqs_top1 > 0 else 0.0
    jqs_top2_hit_rate = (hit_jqs_top2 / count_jqs_top2) if count_jqs_top2 > 0 else 0.0
    sxds_top1_hit_rate = (hit_sxds_top1 / count_sxds_top1) if count_sxds_top1 > 0 else 0.0
    sxds_top2_hit_rate = (hit_sxds_top2 / count_sxds_top2) if count_sxds_top2 > 0 else 0.0
    bf_top1_hit_rate = (hit_bf_top1 / count_bf_top1) if count_bf_top1 > 0 else 0.0
    bf_top2_hit_rate = (hit_bf_top2 / count_bf_top2) if count_bf_top2 > 0 else 0.0

    summary_table = (
        f"=== BeiDan Backfill Hit Rate Summary (Evaluated: {evaluated_count}/{total_matches}) ===\n"
        f"Play 41 (胜平负):    Top-1 = {hit_spf_top1}/{count_spf_top1} ({spf_top1_hit_rate*100:.1f}%) | "
        f"Top-2 = {hit_spf_top2}/{count_spf_top2} ({spf_top2_hit_rate*100:.1f}%)\n"
        f"Play 42 (上下盘单双): Top-1 = {hit_sxds_top1}/{count_sxds_top1} ({sxds_top1_hit_rate*100:.1f}%) | "
        f"Top-2 = {hit_sxds_top2}/{count_sxds_top2} ({sxds_top2_hit_rate*100:.1f}%)\n"
        f"Play 43 (总进球数):   Top-1 = {hit_jqs_top1}/{count_jqs_top1} ({jqs_top1_hit_rate*100:.1f}%) | "
        f"Top-2 = {hit_jqs_top2}/{count_jqs_top2} ({jqs_top2_hit_rate*100:.1f}%)\n"
        f"Play 45 (单场比分):   Top-1 = {hit_bf_top1}/{count_bf_top1} ({bf_top1_hit_rate*100:.1f}%) | "
        f"Top-2 = {hit_bf_top2}/{count_bf_top2} ({bf_top2_hit_rate*100:.1f}%)\n"
    )

    return {
        "total_matches": total_matches,
        "evaluated_matches": evaluated_count,
        "spf_top1_hit_rate": spf_top1_hit_rate,
        "spf_top2_hit_rate": spf_top2_hit_rate,
        "total_mode_hit_rate": total_mode_hit_rate,
        "jqs_top1_hit_rate": jqs_top1_hit_rate,
        "jqs_top2_hit_rate": jqs_top2_hit_rate,
        "sxds_top1_hit_rate": sxds_top1_hit_rate,
        "sxds_top2_hit_rate": sxds_top2_hit_rate,
        "bf_top1_hit_rate": bf_top1_hit_rate,
        "bf_top2_hit_rate": bf_top2_hit_rate,
        "details": details,
        "summary_table": summary_table,
    }


def evaluate_batch_backfill(
    batch_date: str = "2026-11-16",
    truth_file: Optional[Union[str, Path]] = None,
    base_data_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Execute end-to-end batch pipeline and evaluate against backfill ground truth."""
    from beidan.data_prep.agent import DataPrepAgent
    from beidan.match_analysis.agent import MatchAnalysisAgent
    from beidan.betting_rec.agent import BettingRecAgent

    if base_data_dir is None:
        root = _find_repo_root()
        data_dir = root / "data"
    else:
        data_dir = Path(base_data_dir)

    raw_dir = data_dir / "historical_batches" / batch_date / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {raw_dir}")

    truth_map = load_backfill_truth(truth_file)

    dp_agent = DataPrepAgent()
    ma_agent = MatchAnalysisAgent()
    rec_agent = BettingRecAgent()

    quote_files = sorted(raw_dir.glob("quotes_*.json"))
    predictions: List[BeiDanRecommendationReport] = []

    for qf in quote_files:
        meta_file = Path(str(qf).replace(".json", ".meta.json"))
        if not meta_file.exists():
            continue

        with open(qf, "r", encoding="utf-8") as f:
            q_data = json.load(f)
        with open(meta_file, "r", encoding="utf-8") as f:
            m_data = json.load(f)

        received_at = m_data.get("received_at_utc")
        market = dp_agent.process_event(q_data, received_at=received_at, raise_on_error=False)
        if isinstance(market, CleansedMatchMarket):
            analysis = ma_agent.analyze(market)
            report = rec_agent.recommend(analysis)
            predictions.append(report)

    return evaluate_backfill_predictions(predictions, truth_map)
