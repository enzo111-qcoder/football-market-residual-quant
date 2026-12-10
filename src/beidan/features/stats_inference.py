"""Cluster-robust statistical inference, block bootstrap, and multiplicity adjustment (v1.4).

Replaces naive iid standard errors with matchday-clustered and league-season-clustered
Liang-Zeger sandwich estimators, cluster block-bootstrap confidence intervals, and
Benjamini-Hochberg (BH-FDR) / Bonferroni multiple-hypothesis corrections.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class ClusteredStatSummary:
    """Robust statistical summary reporting iid SE, cluster-robust SE, and block-bootstrap CI."""

    n: int
    n_clusters: int
    mean: float
    se_iid: float
    se_cluster: float
    t_cluster: float
    p_cluster: float
    ci_lo_boot: float
    ci_hi_boot: float
    p_boot: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "n": self.n,
            "n_clusters": self.n_clusters,
            "mean": round(self.mean, 5),
            "se_iid": round(self.se_iid, 5),
            "se_cluster": round(self.se_cluster, 5),
            "t_cluster": round(self.t_cluster, 3),
            "p_cluster": round(self.p_cluster, 5),
            "ci_lo_boot": round(self.ci_lo_boot, 5),
            "ci_hi_boot": round(self.ci_hi_boot, 5),
            "p_boot": round(self.p_boot, 5),
        }


def clustered_mean_summary(
    values: Sequence[float],
    clusters: Sequence[object],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ClusteredStatSummary:
    """Compute exact cluster-robust sandwich SE and cluster block-bootstrap CI for a sample mean.

    When every observation belongs to its own unique cluster (G == N), the sandwich variance
    reduces algebraically to the classical unbiased iid variance s^2 / N.
    """
    arr = np.asarray(values, dtype=float)
    cl = np.asarray(clusters)
    valid = np.isfinite(arr)
    arr = arr[valid]
    cl = cl[valid]
    n = len(arr)

    if n == 0:
        return ClusteredStatSummary(0, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)

    mean = float(np.mean(arr))
    if n < 2:
        return ClusteredStatSummary(n, 1, mean, 0.0, 0.0, 0.0, 1.0, mean, mean, 1.0)

    sd_iid = float(np.std(arr, ddof=1))
    se_iid = sd_iid / math.sqrt(n)

    uniq, inv = np.unique(cl, return_inverse=True)
    g = len(uniq)
    if g < 2:
        se_cluster = se_iid
    else:
        resid = arr - mean
        cluster_resid_sums = np.bincount(inv, weights=resid)
        var_cluster = (g / (g - 1.0)) * float(np.sum(cluster_resid_sums**2)) / (n * n)
        se_cluster = math.sqrt(max(var_cluster, 0.0))

    t_cluster = (mean / se_cluster) if se_cluster > 1e-12 else 0.0
    p_cluster = float(2.0 * (1.0 - norm.cdf(abs(t_cluster))))

    # Vectorized cluster block bootstrap (resampling entire clusters with replacement)
    # Percentile CI uses the empirical bootstrap distribution around observed mean;
    # two-sided p_boot imposes H0: mu = 0 via null-recentered cluster residuals with
    # Phipson-Smyth (1 + count) / (B + 1) finite-sample calibration.
    if g < 2 or n_boot <= 0:
        ci_lo, ci_hi, p_boot = mean, mean, p_cluster
    else:
        cluster_sums = np.bincount(inv, weights=arr)
        cluster_null_sums = np.bincount(inv, weights=arr - mean)
        cluster_counts = np.bincount(inv).astype(float)
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, g, size=(n_boot, g))
        boot_den = np.sum(cluster_counts[draws], axis=1)
        boot_means = np.sum(cluster_sums[draws], axis=1) / boot_den
        boot_null_means = np.sum(cluster_null_sums[draws], axis=1) / boot_den
        ci_lo = float(np.quantile(boot_means, alpha / 2.0))
        ci_hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
        extreme = int(np.sum(np.abs(boot_null_means) >= abs(mean) - 1e-15))
        p_boot = float((1 + extreme) / (n_boot + 1))

    return ClusteredStatSummary(
        n=n,
        n_clusters=g,
        mean=mean,
        se_iid=se_iid,
        se_cluster=se_cluster,
        t_cluster=t_cluster,
        p_cluster=p_cluster,
        ci_lo_boot=ci_lo,
        ci_hi_boot=ci_hi,
        p_boot=p_boot,
    )


def benjamini_hochberg_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values for a family of hypotheses."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q_ranked = np.empty(m, dtype=float)
    running_min = 1.0
    for i in range(m - 1, -1, -1):
        val = min(running_min, float(ranked[i]) * m / float(i + 1))
        q_ranked[i] = val
        running_min = val
    q = np.empty(m, dtype=float)
    q[order] = np.clip(q_ranked, 0.0, 1.0)
    return q


def bonferroni_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Compute conservative Bonferroni family-wise adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    if len(p) == 0:
        return np.array([], dtype=float)
    return np.clip(p * float(len(p)), 0.0, 1.0)
