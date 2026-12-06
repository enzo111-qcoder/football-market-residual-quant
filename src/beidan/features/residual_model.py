"""Market-residual offset models and strict walk-forward backtest evaluator.

Core mathematical principle:
    logits = log(p_pinnacle_shin) + X @ W + b
Regularization strength (L2 penalty) is tuned strictly on the validation season
(`2425`) and evaluated blind on the out-of-sample test season (`2526`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax

from beidan.features.engineering import (
    ALL_FEATURE_COLS,
    GROUP1_SCHEDULE,
    GROUP2_LEAGUE_MARKET,
    GROUP3_FORM_BUBBLE,
)


def _logloss_multiclass(probs: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-15
    p = np.clip(probs[np.arange(len(y)), y], eps, 1.0)
    return float(-np.mean(np.log(p)))


def _brier_multiclass(probs: np.ndarray, y: np.ndarray) -> float:
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _logloss_binary(probs: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-15
    p = np.clip(probs, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _brier_binary(probs: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((probs - y) ** 2))


@dataclass
class Residual1X2Model:
    """L2-regularized multinomial logistic regression with Pinnacle log-prob offset."""

    feature_cols: List[str]
    l2_alpha: float
    mean_: np.ndarray
    std_: np.ndarray
    W_: np.ndarray  # shape (n_features, 3)
    b_: np.ndarray  # shape (3,)

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        l2_alpha: float = 100.0,
    ) -> "Residual1X2Model":
        cols = list(feature_cols)
        X_raw = df[cols].to_numpy(dtype=float)
        mean_ = np.mean(X_raw, axis=0)
        std_ = np.std(X_raw, axis=0)
        std_ = np.where(std_ < 1e-8, 1.0, std_)
        X = (X_raw - mean_) / std_

        p_pin = np.clip(df[["p_pin_h", "p_pin_d", "p_pin_a"]].to_numpy(dtype=float), 1e-12, 1.0)
        offset = np.log(p_pin)
        y = df["y_1x2"].to_numpy(dtype=int)
        n, d = X.shape
        onehot = np.zeros((n, 3), dtype=float)
        onehot[np.arange(n), y] = 1.0

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W = params[: d * 3].reshape(d, 3)
            b = params[d * 3 :]
            logits = offset + X @ W + b
            probs = softmax(logits, axis=1)
            ll = -np.sum(onehot * np.log(np.clip(probs, 1e-15, 1.0))) / n
            reg = 0.5 * l2_alpha * float(np.sum(W * W)) / n
            diff = (probs - onehot) / n
            grad_W = X.T @ diff + (l2_alpha / n) * W
            grad_b = np.sum(diff, axis=0)
            return float(ll + reg), np.concatenate([grad_W.ravel(), grad_b])

        init = np.zeros(d * 3 + 3, dtype=float)
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
        W_opt = res.x[: d * 3].reshape(d, 3)
        b_opt = res.x[d * 3 :]
        return cls(cols, l2_alpha, mean_, std_, W_opt, b_opt)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = (df[self.feature_cols].to_numpy(dtype=float) - self.mean_) / self.std_
        p_pin = np.clip(df[["p_pin_h", "p_pin_d", "p_pin_a"]].to_numpy(dtype=float), 1e-12, 1.0)
        logits = np.log(p_pin) + X @ self.W_ + self.b_
        return softmax(logits, axis=1)


@dataclass
class ResidualBinaryModel:
    """L2-regularized binary logistic regression with Pinnacle logit offset."""

    feature_cols: List[str]
    offset_col: str
    target_col: str
    l2_alpha: float
    mean_: np.ndarray
    std_: np.ndarray
    w_: np.ndarray
    b_: float

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        offset_col: str,
        target_col: str,
        l2_alpha: float = 100.0,
    ) -> "ResidualBinaryModel":
        cols = list(feature_cols)
        X_raw = df[cols].to_numpy(dtype=float)
        mean_ = np.mean(X_raw, axis=0)
        std_ = np.std(X_raw, axis=0)
        std_ = np.where(std_ < 1e-8, 1.0, std_)
        X = (X_raw - mean_) / std_

        p0 = np.clip(df[offset_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        offset = np.log(p0 / (1.0 - p0))
        y = df[target_col].to_numpy(dtype=float)
        n, d = X.shape

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            w = params[:d]
            b = params[d]
            logits = offset + X @ w + b
            probs = expit(logits)
            eps = 1e-15
            ll = -np.mean(y * np.log(np.clip(probs, eps, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - probs, eps, 1.0)))
            reg = 0.5 * l2_alpha * float(np.sum(w * w)) / n
            diff = (probs - y) / n
            grad_w = X.T @ diff + (l2_alpha / n) * w
            grad_b = float(np.sum(diff))
            return float(ll + reg), np.concatenate([grad_w, [grad_b]])

        init = np.zeros(d + 1, dtype=float)
        res = minimize(loss_and_grad, init, jac=True, method="L-BFGS-B")
        return cls(cols, offset_col, target_col, l2_alpha, mean_, std_, res.x[:d], float(res.x[d]))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = (df[self.feature_cols].to_numpy(dtype=float) - self.mean_) / self.std_
        p0 = np.clip(df[self.offset_col].to_numpy(dtype=float), 1e-6, 1.0 - 1e-6)
        offset = np.log(p0 / (1.0 - p0))
        return expit(offset + X @ self.w_ + self.b_)


def run_walkforward_backtest(
    feat_df: pd.DataFrame,
    train_seasons: Sequence[str] = ("2122", "2223", "2324"),
    val_seasons: Sequence[str] = ("2425",),
    test_seasons: Sequence[str] = ("2526",),
) -> Dict[str, object]:
    """Run strict chronological walk-forward ablation backtest."""
    train = feat_df.loc[feat_df["season"].isin(train_seasons)].copy()
    val = feat_df.loc[feat_df["season"].isin(val_seasons)].copy()
    test = feat_df.loc[feat_df["season"].isin(test_seasons)].copy()

    p_pin_test = test[["p_pin_h", "p_pin_d", "p_pin_a"]].to_numpy(dtype=float)
    y_test = test["y_1x2"].to_numpy(dtype=int)
    base_ll = _logloss_multiclass(p_pin_test, y_test)
    base_brier = _brier_multiclass(p_pin_test, y_test)
    base_acc = float(np.mean(np.argmax(p_pin_test, axis=1) == y_test))

    feature_sets = {
        "G1_Schedule": GROUP1_SCHEDULE,
        "G2_League_Market": GROUP2_LEAGUE_MARKET,
        "G3_Form_Bubble": GROUP3_FORM_BUBBLE,
        "ALL_Combined": ALL_FEATURE_COLS,
    }
    alphas = [10.0, 50.0, 200.0, 1000.0, 5000.0, 20000.0]

    ablation_1x2 = []
    best_1x2_models: Dict[str, Residual1X2Model] = {}
    for name, cols in feature_sets.items():
        best_alpha = alphas[-1]
        best_val_ll = 1e9
        for alpha in alphas:
            m = Residual1X2Model.fit(train, cols, l2_alpha=alpha)
            val_ll = _logloss_multiclass(m.predict_proba(val), val["y_1x2"].to_numpy(dtype=int))
            if val_ll < best_val_ll:
                best_val_ll = val_ll
                best_alpha = alpha
        # Refit on train + val with validation-selected alpha, test blind on test_seasons
        train_val = pd.concat([train, val], ignore_index=True)
        final_m = Residual1X2Model.fit(train_val, cols, l2_alpha=best_alpha)
        best_1x2_models[name] = final_m
        preds = final_m.predict_proba(test)
        ll = _logloss_multiclass(preds, y_test)
        brier = _brier_multiclass(preds, y_test)
        acc = float(np.mean(np.argmax(preds, axis=1) == y_test))
        ablation_1x2.append({
            "feature_set": name,
            "best_alpha": best_alpha,
            "test_logloss": ll,
            "delta_logloss": ll - base_ll,
            "test_brier": brier,
            "delta_brier": brier - base_brier,
            "test_acc": acc,
        })

    # Over 2.5 residual ablation (only rows with Pinnacle O/U 2.5 odds)
    train_ou = train.loc[train["has_pin_over25"]].copy()
    val_ou = val.loc[val["has_pin_over25"]].copy()
    test_ou = test.loc[test["has_pin_over25"]].copy()
    base_ou_ll = _logloss_binary(test_ou["p_pin_over25"].to_numpy(dtype=float), test_ou["y_over25"].to_numpy(dtype=float))
    base_ou_brier = _brier_binary(test_ou["p_pin_over25"].to_numpy(dtype=float), test_ou["y_over25"].to_numpy(dtype=float))

    ablation_ou = []
    for name, cols in feature_sets.items():
        best_alpha = alphas[-1]
        best_val_ll = 1e9
        for alpha in alphas:
            m = ResidualBinaryModel.fit(train_ou, cols, "p_pin_over25", "y_over25", l2_alpha=alpha)
            val_ll = _logloss_binary(m.predict_proba(val_ou), val_ou["y_over25"].to_numpy(dtype=float))
            if val_ll < best_val_ll:
                best_val_ll = val_ll
                best_alpha = alpha
        tv_ou = pd.concat([train_ou, val_ou], ignore_index=True)
        final_m = ResidualBinaryModel.fit(tv_ou, cols, "p_pin_over25", "y_over25", l2_alpha=best_alpha)
        preds = final_m.predict_proba(test_ou)
        ll = _logloss_binary(preds, test_ou["y_over25"].to_numpy(dtype=float))
        brier = _brier_binary(preds, test_ou["y_over25"].to_numpy(dtype=float))
        ablation_ou.append({
            "feature_set": name,
            "best_alpha": best_alpha,
            "test_logloss": ll,
            "delta_logloss": ll - base_ou_ll,
            "test_brier": brier,
            "delta_brier": brier - base_ou_brier,
        })

    # Structural / Risk Stratification tables across ALL 5 seasons (empirical base rates)
    # and separately on blind test season 2526 for stability verification.
    def _strat_summary(sub: pd.DataFrame) -> Dict[str, float]:
        n = len(sub)
        if n == 0:
            return {"n": 0}
        return {
            "n": n,
            "fav_win": float(np.mean(sub["fav_margin"] >= 1)),
            "blowout_2plus": float(np.mean(sub["y_fav_blowout"])),
            "one_goal": float(np.mean(sub["y_fav_one_goal"])),
            "anti_blowout": float(np.mean(sub["fav_margin"] <= 1)),
            "underdog_unbeaten": float(np.mean(sub["y_underdog_unbeaten"])),
            "over25": float(np.mean(sub["y_over25"])),
            "extreme_goals_0_or_5plus": float(np.mean((sub["total_goals"] == 0) | (sub["total_goals"] >= 5))),
        }

    strat: Dict[str, Dict[str, Dict[str, float]]] = {}
    for split_name, df_split in [("all_5_seasons", feat_df), ("blind_2526", test)]:
        s = {}
        # 1. Confidence tier x Home/Away fav
        s["strong_home_fav (>=65%)"] = _strat_summary(df_split[(df_split["fav_prob"] >= 0.65) & (df_split["is_away_fav"] == 0)])
        s["strong_away_fav (>=65%)"] = _strat_summary(df_split[(df_split["fav_prob"] >= 0.65) & (df_split["is_away_fav"] == 1)])
        s["mid_home_fav (50-65%)"] = _strat_summary(df_split[(df_split["fav_prob"] >= 0.50) & (df_split["fav_prob"] < 0.65) & (df_split["is_away_fav"] == 0)])
        s["mid_away_fav (50-65%)"] = _strat_summary(df_split[(df_split["fav_prob"] >= 0.50) & (df_split["fav_prob"] < 0.65) & (df_split["is_away_fav"] == 1)])
        # 2. Post-intl break vs normal
        s["post_intl_break"] = _strat_summary(df_split[df_split["is_post_intl_break"] == 1])
        s["normal_round"] = _strat_summary(df_split[df_split["is_post_intl_break"] == 0])
        # 3. Win-streak bubble (fav win_streak >= 3 & luck_residual > 0.15) vs solid streak (win_streak >= 3 & luck_residual <= 0.15)
        s["fav_streak_bubble (streak>=3, luck>0.15)"] = _strat_summary(
            df_split[(df_split["fav_prob"] >= 0.50) & (df_split["fav_win_streak"] >= 3) & (df_split["fav_luck_residual"] > 0.15)]
        )
        s["fav_streak_solid (streak>=3, luck<=0.15)"] = _strat_summary(
            df_split[(df_split["fav_prob"] >= 0.50) & (df_split["fav_win_streak"] >= 3) & (df_split["fav_luck_residual"] <= 0.15)]
        )
        # 4. Per-league for mid-favs (50-65%)
        for lg in ["E0", "D1", "I1", "SP1", "F1"]:
            s[f"league_{lg}_all"] = _strat_summary(df_split[df_split["league"] == lg])
        strat[split_name] = s

    return {
        "counts": {"train": len(train), "val": len(val), "test": len(test), "total": len(feat_df)},
        "baseline_1x2": {"logloss": base_ll, "brier": base_brier, "acc": base_acc},
        "ablation_1x2": ablation_1x2,
        "baseline_ou25": {"logloss": base_ou_ll, "brier": base_ou_brier, "n_test": len(test_ou)},
        "ablation_ou25": ablation_ou,
        "stratification": strat,
    }
