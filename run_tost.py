"""Two one-sided tests (TOST) for paired baseline/coarsening experiments.

Reads the repeated scaffold-CV rows in results/summary_per_rep.csv or
results/raw/*.csv. Matching units are (dataset, rep, fold). Default TOST
bound is +/-0.03 AUC.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import t


BASELINE_METHOD = "baseline"
COARSENING_METHOD = "coarsening"
ID_COLS = ["dataset", "rep", "fold"]
DECIMALS = 6


def load_results(raw_dir: Path, per_rep_path: Path) -> pd.DataFrame:
    if per_rep_path.exists():
        df = pd.read_csv(per_rep_path)
    else:
        files = sorted(raw_dir.glob("*.csv"))
        if not files:
            raise FileNotFoundError("No results found in results/raw or results/summary_per_rep.csv")

        df = pd.concat((pd.read_csv(path) for path in files), ignore_index=True)
        df = (
            df.groupby(["dataset", "method", "rep", "fold"], as_index=False)
              [["test_auc"]]
              .mean()
        )

    return df


def merge_methods(df: pd.DataFrame) -> pd.DataFrame:
    required = set(ID_COLS + ["method", "test_auc"])
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {sorted(missing)}")

    baseline = df[df["method"] == BASELINE_METHOD].copy()
    coarsening = df[df["method"] == COARSENING_METHOD].copy()

    baseline = baseline.rename(columns={"test_auc": "auc_baseline"})
    coarsening = coarsening.rename(columns={"test_auc": "auc_coarsening"})

    merged = pd.merge(
        baseline[ID_COLS + ["auc_baseline"]],
        coarsening[ID_COLS + ["auc_coarsening"]],
        on=ID_COLS,
        how="inner",
        validate="one_to_one",
    )

    if merged.empty:
        raise ValueError("No matched baseline/coarsening partitions were found")

    return merged.sort_values(ID_COLS).reset_index(drop=True)


def tost_paired(difference: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """Paired TOST for H1: -margin < mean_difference < margin."""
    diff = np.asarray(difference, dtype=float)
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    if n < 2:
        raise ValueError("TOST requires at least two paired observations")

    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))
    se = std_diff / np.sqrt(n)

    if se == 0:
        t1 = np.inf if mean_diff > -margin else (np.inf if mean_diff == -margin else -np.inf)
        t2 = np.inf if mean_diff < margin else (np.inf if mean_diff == margin else -np.inf)
        p1 = 0.0 if t1 > 0 else 1.0
        p2 = 0.0 if t2 < 0 else 1.0
    else:
        t1 = (mean_diff + margin) / se
        t2 = (mean_diff - margin) / se
        df = n - 1
        p1 = float(t.sf(t1, df=df))
        p2 = float(t.cdf(t2, df=df))

    df = n - 1
    t_crit = float(t.ppf(1.0 - alpha, df=df))
    ci90_low = mean_diff - t_crit * se
    ci90_high = mean_diff + t_crit * se

    p_equivalence = max(p1, p2)
    equivalent = bool(p_equivalence < alpha)

    return {
        "n_pairs": n,
        "mean_difference": mean_diff,
        "std_difference": std_diff,
        "margin": margin,
        "ci90_low": ci90_low,
        "ci90_high": ci90_high,
        "t_lower": t1,
        "p_lower": p1,
        "t_upper": t2,
        "p_upper": p2,
        "p_equivalence": p_equivalence,
        "equivalent_at_alpha": equivalent,
        "decision": "Equivalent" if equivalent else "Not equivalent",
    }


def process_dataset(merged: pd.DataFrame, auc_margin: float,
                    alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    paired_rows = []
    tost_rows = []

    for dataset, data in merged.groupby("dataset", sort=True):
        data = data.copy()
        data["diff_auc_coarsening_minus_baseline"] = data["auc_coarsening"] - data["auc_baseline"]
        data["mean_auc_baseline"] = data["auc_baseline"].mean()
        data["mean_auc_coarsening"] = data["auc_coarsening"].mean()
        paired_rows.append(data)

        result = tost_paired(data["diff_auc_coarsening_minus_baseline"].values, auc_margin, alpha)
        tost_rows.append({
            "dataset": dataset,
            "metric": "AUC",
            "baseline_mean": data["auc_baseline"].mean(),
            "coarsening_mean": data["auc_coarsening"].mean(),
            "margin_type": "absolute AUC points",
            **result,
        })

    paired = pd.concat(paired_rows, ignore_index=True)
    tost = pd.DataFrame(tost_rows)

    numeric = tost.select_dtypes(include=[np.number]).columns
    tost[numeric] = tost[numeric].round(DECIMALS)
    paired_numeric = paired.select_dtypes(include=[np.number]).columns
    paired[paired_numeric] = paired[paired_numeric].round(DECIMALS)

    return paired, tost


def write_outputs(output_dir: Path, paired: pd.DataFrame, tost: pd.DataFrame) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    paired.to_csv(output_dir / "tost_paired_partitions.csv", index=False)
    tost.to_csv(output_dir / "tost_results.csv", index=False)

    excel_path = output_dir / "tost_results.xlsx"
    try:
        with pd.ExcelWriter(excel_path, engine="xlsxwriter") as writer:
            tost.to_excel(writer, sheet_name="TOST_results", index=False)
            paired.to_excel(writer, sheet_name="paired_partitions", index=False)

            summary_cols = [
                "dataset", "metric", "baseline_mean", "coarsening_mean",
                "margin", "ci90_low", "ci90_high", "p_equivalence", "decision"
            ]
            tost[summary_cols].to_excel(writer, sheet_name="summary", index=False)
    except ImportError:
        print("Warning: xlsxwriter is unavailable; Excel output was skipped.")

    print(f"Paired data: {output_dir / 'tost_paired_partitions.csv'}")
    print(f"TOST results: {output_dir / 'tost_results.csv'}")
    if excel_path.exists():
        print(f"Excel report: {excel_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired TOST for baseline vs. graph coarsening")
    parser.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    parser.add_argument("--per-rep", type=Path, default=Path("results/summary_per_rep.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/statistical"))
    parser.add_argument("--auc-margin", type=float, default=0.03,
                        help="Symmetric equivalence margin for AUC, in absolute points")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    if args.auc_margin < 0:
        raise ValueError("Equivalence margins must be non-negative")
    if not 0 < args.alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    df = load_results(args.raw_dir, args.per_rep)
    merged = merge_methods(df)
    paired, tost = process_dataset(merged, args.auc_margin, args.alpha)
    write_outputs(args.output_dir, paired, tost)

    print("\nTOST summary:")
    print(tost[["dataset", "metric", "margin", "ci90_low", "ci90_high",
                "p_equivalence", "decision"]].to_string(index=False))


if __name__ == "__main__":
    main()
