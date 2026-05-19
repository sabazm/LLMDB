#!/usr/bin/env python3
"""
Generate the main result figure:
Success rate vs. schema depth for RAW / CANON / CANON+REPAIR.

Expected input files in the current directory (or adjust FILES below):
- metrics_depth_50_RAW.csv
- metrics_depth_50_CANON.csv
- metrics_depth_50_CANON_REPAIR.csv
- metrics_depth_100_RAW.csv
- metrics_depth_100_CANON.csv
- metrics_depth_100_CANON_REPAIR.csv

Outputs:
- success_rate_vs_depth.pdf
- success_rate_vs_depth.png
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# -----------------------------
# Configure input files here
# -----------------------------
FILES = [
    "metrics_depth_50_RAW.csv",
    "metrics_depth_50_CANON.csv",
    "metrics_depth_50_CANON_REPAIR.csv",
    "metrics_depth_100_RAW.csv",
    "metrics_depth_100_CANON.csv",
    "metrics_depth_100_CANON_REPAIR.csv",
]

OUTPUT_PDF = "success_rate_vs_depth.pdf"
OUTPUT_PNG = "success_rate_vs_depth.png"


def infer_mode_from_filename(path: str) -> str:
    name = Path(path).stem.upper()
    if "CANON_REPAIR" in name or "CANON+REPAIR" in name:
        return "CANON+REPAIR"
    if re.search(r"(^|_)CANON($|_)", name):
        return "CANON"
    if "RAW" in name:
        return "RAW"
    return "UNKNOWN"


def infer_rows_from_filename(path: str) -> int | None:
    m = re.search(r"metrics_depth_(\d+)_", Path(path).stem)
    return int(m.group(1)) if m else None


def extract_depth(schema_name: str) -> int | None:
    m = re.match(r"depth_(\d+)$", str(schema_name))
    return int(m.group(1)) if m else None


def load_and_aggregate(files: list[str]) -> pd.DataFrame:
    frames = []

    for file in files:
        if not os.path.exists(file):
            print(f"Skipping missing file: {file}")
            continue

        df = pd.read_csv(file)

        # Normalize / backfill columns if needed
        if "mode" not in df.columns:
            df["mode"] = infer_mode_from_filename(file)

        if "rows_per_table" not in df.columns or df["rows_per_table"].isna().all():
            inferred_rows = infer_rows_from_filename(file)
            df["rows_per_table"] = inferred_rows

        df["depth"] = df["schema_name"].map(extract_depth)
        df = df[df["depth"].notna()].copy()
        df["depth"] = df["depth"].astype(int)
        df["ok"] = df["ok"].astype(int)

        frames.append(df)

    if not frames:
        raise FileNotFoundError("No valid CSV files found.")

    all_df = pd.concat(frames, ignore_index=True)

    agg = (
        all_df.groupby(["rows_per_table", "mode", "depth"], as_index=False)
        .agg(
            success_rate=("ok", "mean"),
            n_runs=("ok", "size"),
            n_success=("ok", "sum"),
        )
        .sort_values(["rows_per_table", "mode", "depth"])
    )

    return agg


def plot_success_vs_depth(agg: pd.DataFrame, out_pdf: str, out_png: str) -> None:
    row_settings = sorted(agg["rows_per_table"].dropna().unique())
    n_panels = len(row_settings)

    if n_panels == 0:
        raise ValueError("No row settings available to plot.")

    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(6 * n_panels, 4),
        squeeze=False,
    )
    axes = axes[0]

    mode_order = ["RAW", "CANON", "CANON+REPAIR"]

    for ax, rows in zip(axes, row_settings):
        sub = agg[agg["rows_per_table"] == rows]

        for mode in mode_order:
            mdf = sub[sub["mode"] == mode].sort_values("depth")
            if mdf.empty:
                continue

            ax.plot(
                mdf["depth"],
                mdf["success_rate"],
                marker="o",
                linewidth=2,
                label=mode,
            )

            # annotate with x/y counts like 4/5 if desired
            for _, r in mdf.iterrows():
                ax.annotate(
                    f"{int(r['n_success'])}/{int(r['n_runs'])}",
                    (r["depth"], r["success_rate"]),
                    textcoords="offset points",
                    xytext=(0, 6),
                    ha="center",
                    fontsize=8,
                )

        ax.set_title(f"Rows per table = {int(rows)}")
        ax.set_xlabel("Schema depth")
        ax.set_ylabel("Success rate")
        ax.set_xticks(sorted(sub["depth"].unique()))
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Success Rate vs. Schema Depth", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Wrote: {out_pdf}")
    print(f"Wrote: {out_png}")


def main() -> None:
    agg = load_and_aggregate(FILES)
    print("\nAggregated data:")
    print(agg.to_string(index=False))
    plot_success_vs_depth(agg, OUTPUT_PDF, OUTPUT_PNG)


if __name__ == "__main__":
    main()