"""Statistical tests between conditions."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from utils import logger


def parametric(data_set1, data_set2):
    set1_normal = stats.normaltest(data_set1).pvalue > 0.05
    set2_normal = stats.normaltest(data_set2).pvalue > 0.05

    return min(set1_normal, set2_normal)


def statistical_analysis(data_set1: list, data_set2: list):
    if parametric(data_set1, data_set2):
        t_statistic, p_value = stats.ttest_ind(data_set1, data_set2)
        test_type = "t-test"
    else:
        t_statistic, p_value = stats.mannwhitneyu(data_set1, data_set2)
        test_type = "Mann-Whitney U test"
    return test_type, t_statistic, p_value


def get_stars(p_value):
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return "ns"


def pairwise_condition_stats(datasets, condition_order, min_n=8) -> pd.DataFrame:
    """Test every pair of conditions for each (source_table, marker, measurement, data).

    Non-finite values are dropped; comparisons with a group smaller than
    ``min_n`` are skipped. Adds a Bonferroni correction over the pairwise
    comparisons of each measurement.
    """
    rows = []
    for source_table, marker, measurement, data in datasets:
        pair_rows = []
        for group_1, group_2 in combinations(condition_order, 2):
            values = []
            for group in (group_1, group_2):
                v = data.loc[data["condition"] == group, measurement].to_numpy(
                    dtype=float
                )
                values.append(v[np.isfinite(v)])
            a, b = values
            if min(len(a), len(b)) < min_n:
                logger(
                    f"Skipping stats for {marker} {measurement} {group_1} vs {group_2}: "
                    f"n={len(a)}/{len(b)} < {min_n}"
                )
                continue
            test_type, statistic, p_value = statistical_analysis(a, b)
            pair_rows.append(
                {
                    "source_table": source_table,
                    "marker": marker,
                    "measurement": measurement,
                    "group_1": group_1,
                    "group_2": group_2,
                    "n_1": len(a),
                    "n_2": len(b),
                    "mean_1": np.mean(a),
                    "mean_2": np.mean(b),
                    "sd_1": np.std(a, ddof=1),
                    "sd_2": np.std(b, ddof=1),
                    "median_1": np.median(a),
                    "median_2": np.median(b),
                    "normality_p_1": stats.normaltest(a).pvalue,
                    "normality_p_2": stats.normaltest(b).pvalue,
                    "test": test_type,
                    "statistic": statistic,
                    "p_value": p_value,
                    "stars": get_stars(p_value),
                }
            )
        for row in pair_rows:
            row["n_comparisons"] = len(pair_rows)
            row["p_bonferroni"] = min(row["p_value"] * len(pair_rows), 1.0)
            row["stars_bonferroni"] = get_stars(row["p_bonferroni"])
        rows.extend(pair_rows)
    return pd.DataFrame(rows)
