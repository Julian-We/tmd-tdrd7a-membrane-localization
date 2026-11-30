"""Pipeline: measure every sample, write tables, plot, and test conditions."""

from time import time

import matplotlib.pyplot as plt
import pandas as pd
import yaml

import config as cfg
from measure import (
    build_edge_granule_table,
    load_models,
    load_sample,
    measure_sample,
    representative_cells,
    stat_datasets,
)
from plotting import (
    apply_paper_style,
    draw_contact_row,
    plot_cell_measurements,
    plot_edge_granules,
    plot_kdes,
)
from stats import pairwise_condition_stats
from utils import logger, make_progress, save_log

PIXEL_COLUMNS = [
    "cell_uid",
    "condition",
    "marker",
    "distance_from_cell",
    "intensity",
    "is_ring",
]


def main():
    run_start_time = time()
    output_dir = cfg.OUTPUT_DIR
    logger(f"Root directory: {cfg.ROOT}")
    logger(f"Output directory: {output_dir}")
    output_dir.mkdir(exist_ok=True, parents=True)

    samples = [
        p for p in cfg.ROOT.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]
    logger(f"Found {len(samples)} samples to process.")
    logger(f"Models directory: {cfg.MODELS_DIR}")
    logger(f"Granule mask method: {cfg.MASK_METHOD}")

    if cfg.RECOMPUTE_MASKS:
        logger("Recomputing masks for all samples.")
        models = load_models()
    else:
        logger("Using precomputed masks for all samples.")
        models = None

    # ---- Measure every sample, drawing the QC contact sheet along the way ----
    fig_sheet, ax_sheet = plt.subplots(
        len(samples), 3, figsize=(9, len(samples) * 3), squeeze=False
    )
    results_pixel, results_granules, results_cell = [], [], []
    with make_progress() as progress:
        task = progress.add_task("Measuring samples", total=len(samples))
        for sample_dir, ax_row in zip(samples, ax_sheet):
            progress.update(task, description=f"Measuring {sample_dir.name}")
            sample = load_sample(sample_dir, models)
            pixel_dfs, granule_rows, cell_rows, ring_mask, labels_by_marker = (
                measure_sample(sample)
            )
            results_pixel.extend(pixel_dfs)
            results_granules.extend(granule_rows)
            results_cell.extend(cell_rows)
            draw_contact_row(ax_row, sample, ring_mask, labels_by_marker)
            progress.advance(task)

    contact_sheet_path = output_dir / f"contact_sheet_{cfg.MASK_METHOD}.png"
    fig_sheet.suptitle(f"Granule masks: {cfg.MASK_METHOD}")
    fig_sheet.savefig(contact_sheet_path, dpi=cfg.CONTACT_SHEET_DPI)
    plt.close(fig_sheet)
    logger(f"Saved contact sheet to {contact_sheet_path}")

    # ---- Tables ----
    df = (
        pd.concat(results_pixel, ignore_index=True)
        if results_pixel
        else pd.DataFrame(columns=PIXEL_COLUMNS)
    )
    df_per_cell = (
        df.groupby(["cell_uid", "condition", "marker"]).agg("mean").reset_index()
    )
    condition_counts = (
        df.drop_duplicates("cell_uid")["condition"].value_counts().to_dict()
    )
    logger(f"Samples per condition: {condition_counts}")
    logger(f"Total pixel measurements collected: {len(df)}")
    logger(f"Saving pixel measurements to {output_dir / 'pixel_measurements.csv'}")
    df.to_csv(output_dir / "pixel_measurements.csv", index=False)

    df_granules = pd.DataFrame(results_granules)
    logger(f"Total granule measurements collected: {len(df_granules)}")
    logger(f"Saving granule measurements to {output_dir / 'granule_measurements.csv'}")
    df_granules.to_csv(output_dir / "granule_measurements.csv", index=False)

    df_ring = build_edge_granule_table(df_granules)
    df_ring.to_csv(output_dir / "gra_edge_granule_percentage.csv", index=False)

    df_cell = pd.DataFrame(results_cell)
    df_cell.to_csv(output_dir / "cell_measurements.csv", index=False)
    logger(f"Saved per-cell measurements to {output_dir / 'cell_measurements.csv'}")

    representative_path = output_dir / "representative_cells.yaml"
    with open(representative_path, "w") as f:
        yaml.safe_dump(representative_cells(df_ring, df_cell), f, sort_keys=False)
    logger(f"Saved representative cell UIDs to {representative_path}")

    present = set(df_ring.get("condition", [])) | set(df_cell.get("condition", []))
    condition_order = [c for c in cfg.CONDITION_ORDER if c in present]

    # ---- Plots ----
    apply_paper_style()
    plot_kdes(df_per_cell, df_granules, output_dir)
    plot_edge_granules(df_ring, condition_order, output_dir)
    plot_cell_measurements(df_cell, condition_order, output_dir)

    # ---- Statistics (per-cell values, n = cells) ----
    df_stats = pairwise_condition_stats(
        stat_datasets(df_ring, df_cell), condition_order, min_n=cfg.MIN_N_STATS
    )
    stats_path = output_dir / "condition_statistics.csv"
    df_stats.to_csv(stats_path, index=False)
    n_significant = int((df_stats["p_value"] < 0.05).sum()) if len(df_stats) else 0
    logger(
        f"Saved {len(df_stats)} pairwise condition comparisons "
        f"({n_significant} with p < 0.05, uncorrected) to {stats_path}"
    )

    logger(
        f"Finished processing {len(samples)} samples in {time() - run_start_time:.1f}s"
    )
    save_log(output_dir / "processing.txt", verbose=False)


if __name__ == "__main__":
    main()
