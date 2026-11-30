"""Figures: QC contact sheet and per-condition summary plots."""

import matplotlib.pyplot as plt
import seaborn as sns

import config as cfg
from measure import cell_table_for_marker
from utils import logger


def apply_paper_style():
    plt.rcParams.update(cfg.PAPER_STYLE)


def draw_contact_row(ax_row, sample, ring_mask, labels_by_marker):
    """One contact-sheet row: NLS with cell/nucleus/ring outlines, GRA, DND."""
    ax_nls, ax_gra, ax_dnd = ax_row
    ax_nls.imshow(sample["img_nls"], cmap="gray")
    ax_nls.contour(sample["seg_cell"], colors="r", linewidths=0.5)
    ax_nls.contour(sample["seg_nucleus"], colors="b", linewidths=0.5)
    ax_nls.contour(ring_mask, colors="g", linewidths=0.5)
    ax_nls.set_title("NLS")
    for ax, name in [(ax_gra, "gra"), (ax_dnd, "dnd")]:
        ax.imshow(sample[f"img_{name}"], cmap="gray")
        ax.set_title(f"{name.upper()} ({cfg.MASK_METHOD})")
        # Exactly the (cell-cropped) mask used for the measurements
        ax.contour(
            labels_by_marker[name] > 0, levels=[0.5], colors="y", linewidths=0.8
        )
    for ax in ax_row:
        ax.axis("off")


def strip_median_plot(data, y, ax, order, palette):
    """Jittered points per condition with a black median tick and SD bars."""
    sns.stripplot(
        data=data,
        x="condition",
        y=y,
        hue="condition",
        order=order,
        hue_order=order,
        palette=palette,
        alpha=0.4,
        size=2,
        jitter=0.3,
        legend=False,
        ax=ax,
    )
    sns.pointplot(
        data=data,
        x="condition",
        y=y,
        hue="condition",
        order=order,
        hue_order=order,
        estimator="median",
        errorbar="sd",
        capsize=0.075,
        linestyle="none",
        markersize=10,
        marker="_",
        markeredgewidth=1,
        err_kws=dict(linewidth=0.4, color="black"),
        palette="dark:black",
        zorder=5,
        legend=False,
        ax=ax,
    )
    sns.despine(ax=ax)


def _kde(data, x, title, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.kdeplot(
        data=data,
        x=x,
        hue="condition",
        ax=ax,
        fill=True,
        common_norm=False,
        alpha=0.5,
    )
    fig.suptitle(title)
    fig.savefig(path, dpi=cfg.FIGURE_DPI)
    plt.close(fig)


def plot_kdes(df_per_cell, df_granules, output_dir):
    path = output_dir / "gra_distance_kde.png"
    _kde(
        df_per_cell.query("marker == 'gra'"),
        "distance_from_cell",
        "Distance from GRA pixels to cell edge by condition and cell_uid",
        path,
    )
    logger(f"Saved GRA pixel-distance KDE to {path}")

    path = output_dir / "gra_granule_distance_kde.png"
    _kde(
        df_granules.query("marker == 'gra'"),
        "granule_distance_from_cell",
        "Distance from GRA granules to cell edge by condition and cell_uid",
        path,
    )
    logger(f"Saved GRA granule-distance KDE to {path}")


def plot_edge_granules(df_ring, condition_order, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(2, 2))
    for ax, col, ylabel in zip(
        axes,
        ["pct_area", "pct_number"],
        ["Edge granules (% of area)", "Edge granules (% of number)"],
    ):
        if len(df_ring):
            strip_median_plot(df_ring, col, ax, condition_order, cfg.COLOR_PALETTE)
        ax.set_ylabel(ylabel)
        ax.set_ylim(-2, None)

    fig.suptitle("GRA granules at the cell boundary (per cell)")
    fig.tight_layout()
    path = output_dir / "gra_edge_granule_percentage.png"
    fig.savefig(path, dpi=cfg.FIGURE_DPI)
    plt.close(fig)
    logger(f"Saved GRA edge-granule percentage plot to {path}")


def plot_cell_measurements(df_cell, condition_order, output_dir):
    measurements = cfg.CELL_MEASUREMENTS
    fig, axes = plt.subplots(
        len(cfg.MARKERS),
        len(measurements),
        figsize=(2 * len(measurements), 4 * len(cfg.MARKERS)),
        squeeze=False,
    )
    for row, marker in enumerate(cfg.MARKERS):
        df_marker = cell_table_for_marker(df_cell, marker)
        for col, (measurement, title) in enumerate(measurements.items()):
            ax = axes[row, col]
            if len(df_marker):
                strip_median_plot(
                    df_marker, measurement, ax, condition_order, cfg.COLOR_PALETTE
                )
            ax.set_title(f"{marker.upper()}: {title}")
            ax.set_ylabel(measurement, fontsize=7)
            ax.set_xlabel("")
    fig.suptitle("Per-cell measurements (NLS-normalized)")
    fig.tight_layout()
    path = output_dir / "cell_measurements.png"
    fig.savefig(path, dpi=cfg.FIGURE_DPI)
    plt.close(fig)
    logger(f"Saved per-cell measurement plot to {path}")
