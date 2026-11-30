"""Per-sample loading and measurement, plus aggregation of per-cell tables."""

import re

import numpy as np
import pandas as pd
import tifffile as tiff
from scipy import ndimage as ndi
from skimage.measure import label, regionprops

import config as cfg
from filtering import segment_spots
from utils import extract_date, get_ring_mask, logger, select_center_object


def parse_condition(dirname: str) -> str:
    """Map a sample directory name to its experimental condition."""
    dirname = dirname.lower()
    # Match "mo1"/"mo27"/"tmd" as exact terms, not substrings, so e.g.
    # "mo10", "mo11", ... "mo19" don't get misclassified as "mo1".
    is_mo27 = re.search(r"(?<!\d)mo27(?!\d)", dirname) is not None
    is_mo1 = re.search(r"(?<!\d)mo1(?!\d)", dirname) is not None
    is_tmd = re.search(r"(?<!\d)tmd(?!\d)", dirname) is not None

    if is_mo27 and not is_tmd:
        return "KD"
    if is_mo27 and is_tmd:
        return "TMD"
    if is_mo1 and not is_tmd:
        return "CTRL"
    # Note: mo1 + tmd is not a valid experimental condition.
    raise ValueError(f"Unknown condition for sample: {dirname}")


def load_models():
    """Load the µSAM models. Imported lazily: micro_sam/torch take ~5 s to import."""
    from segmenter import SegmentationModel

    common = dict(model_type="vit_l_lm")
    return {
        "nucleus": SegmentationModel(
            path=cfg.MODELS_DIR / "sam_large_blobs_up1_39588443",
            friendly_name="µSAM Nucleus (NLS) model",
            cell_compartment="nucleus",
            upsampling_factor=1,
            **common,
        ),
        "cell": SegmentationModel(
            path=cfg.MODELS_DIR / "sam_large_blobs_up1_39680278",
            friendly_name="µSAM Cell (NLS) model",
            cell_compartment="cell",
            upsampling_factor=1,
            **common,
        ),
        "granules": SegmentationModel(
            path=cfg.MODELS_DIR / "sam_granules_refined_up3_34917658",
            friendly_name="µSAM Granules model",
            cell_compartment="granules",
            upsampling_factor=3,
            **common,
        ),
    }


def _compute_masks(models, img_nls, img_gra, img_dnd, mask_dir):
    seg_nucleus = label(models["nucleus"].segment(img_nls))
    seg_cell = label(select_center_object(label(models["cell"].segment(img_nls))))
    seg_gra = label(models["granules"].segment(img_gra))
    seg_dnd = label(models["granules"].segment(img_dnd))
    seg_background = np.zeros_like(seg_nucleus, dtype=np.uint8)
    seg_background[seg_cell == 0] = 1

    tiff.imwrite(mask_dir / "nucleus.tif", seg_nucleus.astype("uint8"), imagej=True)
    tiff.imwrite(mask_dir / "cell.tif", seg_cell.astype("uint8"), imagej=True)
    tiff.imwrite(mask_dir / "gra.tif", seg_gra)
    tiff.imwrite(mask_dir / "dnd.tif", seg_dnd)
    tiff.imwrite(mask_dir / "background.tif", label(seg_background))
    logger(f"Computed and saved masks to {mask_dir}")
    return seg_nucleus, seg_cell, seg_gra, seg_dnd


def _load_masks(mask_dir):
    # Granule masks are only needed when not using MAD spot detection
    names = ["nucleus", "cell"] + ([] if cfg.USE_MAD_MASKS else ["gra", "dnd"])
    masks = {n: label(tiff.imread(mask_dir / f"{n}.tif")) for n in names}
    logger(f"Loaded precomputed masks from {mask_dir}")
    return masks["nucleus"], masks["cell"], masks.get("gra"), masks.get("dnd")


def load_sample(sample_dir, models=None) -> dict:
    """Read raw image (projected) and masks for one sample directory."""
    logger(f"Processing sample: {sample_dir.name}")
    condition = parse_condition(sample_dir.name)
    logger(f"Assigned condition: {condition}")
    date = extract_date(sample_dir.name)
    cell_uid, _ = sample_dir.name.split("__", 1)

    raw_img_dir = sample_dir / "original_raw"
    raw_img_path = next(raw_img_dir.glob("*.tif"), None)
    if raw_img_path is None:
        logger(f"ERROR: no raw .tif file found in {raw_img_dir}")
        raise FileNotFoundError(f"No raw .tif file found in {raw_img_dir}")
    logger(f"Raw image: {raw_img_path.name}")
    mask_dir = sample_dir / "masks"
    for dir_path in [mask_dir, sample_dir / "images"]:
        dir_path.mkdir(exist_ok=True, parents=True)

    img_projected = cfg.PROJECTION_FUNCTION(tiff.imread(raw_img_path), axis=0)
    logger(f"Projected image shape: {img_projected.shape}")

    if date == cfg.NO_DND_DATE:
        img_gra, img_nls = img_projected
        img_dnd = np.zeros_like(img_nls, dtype=np.float32)
    else:
        img_nls, img_gra, img_dnd = img_projected

    if models is not None:
        masks = _compute_masks(models, img_nls, img_gra, img_dnd, mask_dir)
    else:
        masks = _load_masks(mask_dir)
    seg_nucleus, seg_cell, seg_gra, seg_dnd = masks

    return dict(
        cell_uid=cell_uid,
        condition=condition,
        date=date,
        img_nls=img_nls,
        img_gra=img_gra,
        img_dnd=img_dnd,
        seg_nucleus=seg_nucleus,
        seg_cell=seg_cell,
        seg_granules={"gra": seg_gra, "dnd": seg_dnd},
    )


def _spot_labels(name, raw_image, sample):
    """Granule labels for one marker, from MAD spot detection or µSAM masks."""
    if cfg.USE_MAD_MASKS:
        spot_labels, n_spots, spot_threshold = segment_spots(
            raw_image,
            sigma=cfg.DOG_SIGMA,
            k=cfg.MAD_K,
            min_area=cfg.MIN_SPOT_AREA,
            offset=cfg.CAMERA_OFFSET,
            stabilize=cfg.STABILIZE_INTENSITY,
        )
        logger(
            f"{name}: MAD spot threshold={spot_threshold:.3f}, "
            f"raw spots detected={n_spots}"
        )
        return spot_labels
    if name not in sample["seg_granules"]:
        raise ValueError(f"Unknown marker name: {name}")
    return sample["seg_granules"][name]


def measure_sample(sample: dict):
    """Measure one sample.

    Returns (pixel_dfs, granule_rows, cell_rows, ring_mask, labels_by_marker);
    labels_by_marker holds the cell-cropped granule labels used for measuring.
    """
    cell_uid, condition, date = sample["cell_uid"], sample["condition"], sample["date"]
    img_nls, seg_cell = sample["img_nls"], sample["seg_cell"]
    cell_mask = seg_cell > 0

    seg_cell_ring = get_ring_mask(
        seg_cell, thickness=cfg.MEMBRANE_THICKNESS, pixel_size=cfg.PIXEL_SIZE
    )
    ring_mask = seg_cell_ring > 0
    # Cell interior excluding the edge ring
    center_mask = cell_mask & ~ring_mask
    distance_from_cell = ndi.distance_transform_edt(cell_mask) * cfg.PIXEL_SIZE

    # Normalize images to nls
    cell_mean_nls = np.mean(img_nls[cell_mask])
    logger(f"Cell mean NLS intensity (normalization factor): {cell_mean_nls:.4f}")
    nls_ring_mean = np.mean(img_nls[ring_mask])

    pixel_dfs, granule_rows, cell_rows = [], [], {}
    labels_by_marker = {}
    for name, raw_image in [("gra", sample["img_gra"]), ("dnd", sample["img_dnd"])]:
        intensity_image = raw_image / cell_mean_nls

        labels = np.where(cell_mask, _spot_labels(name, raw_image, sample), 0)
        labels_by_marker[name] = labels
        valid_mask = labels > 0

        pixel_dfs.append(
            pd.DataFrame(
                {
                    "cell_uid": cell_uid,
                    "condition": condition,
                    "marker": name,
                    "distance_from_cell": distance_from_cell[valid_mask],
                    "intensity": intensity_image[valid_mask],
                    "is_ring": ring_mask[valid_mask],
                }
            )
        )

        ring_mean = np.mean(intensity_image[ring_mask])
        cell_mean = np.mean(intensity_image[cell_mask])
        cell_rows[name] = {
            "cell_uid": cell_uid,
            "condition": condition,
            "marker": name,
            "date": date,
            "mean_ring_intensity": ring_mean,
            "mean_cell_intensity": cell_mean,
            "sum_ring_and_granule_intensity": np.sum(
                intensity_image[ring_mask & valid_mask]
            ),
            "rel_mean_ring_intensity_to_cell": ring_mean / cell_mean,
            "rel_mean_ring_intensity_to_center": ring_mean
            / np.mean(intensity_image[center_mask]),
            # Raw granule-channel ring intensity over raw NLS ring intensity
            "rel_mean_ring_intensity_granule_over_cell_intensities": np.mean(
                raw_image[ring_mask]
            )
            / nls_ring_mean,
        }

        labels = label(labels)
        props = regionprops(labels, intensity_image=intensity_image)
        logger(
            f"{name}: {int(valid_mask.sum())} pixels above threshold within cell, "
            f"{len(props)} granules detected (cell {cell_uid})"
        )
        # One pass over the image instead of a full-image comparison per granule
        touches_ring = (
            ndi.maximum(ring_mask, labels, index=[r.label for r in props])
            if props
            else []
        )
        for region, is_ring in zip(props, touches_ring):
            cy, cx = region.centroid
            granule_rows.append(
                {
                    "cell_uid": cell_uid,
                    "condition": condition,
                    "marker": name,
                    "granule_id": region.label,
                    "granule_area": region.area * (cfg.PIXEL_SIZE**2),
                    "granule_mean_intensity": region.intensity_mean,
                    "granule_centroid_x": cx,
                    "granule_centroid_y": cy,
                    "granule_distance_from_cell": distance_from_cell[int(cy), int(cx)],
                    "is_ring": bool(is_ring),
                }
            )

    return (
        pixel_dfs,
        granule_rows,
        list(cell_rows.values()),
        ring_mask,
        labels_by_marker,
    )


def build_edge_granule_table(df_granules: pd.DataFrame) -> pd.DataFrame:
    """Per cell: percentage of GRA granules (by number and area) at the cell edge."""
    df_gra = df_granules.query("marker == 'gra'").assign(
        ring_area=lambda d: d["granule_area"] * d["is_ring"]
    )
    df_ring = (
        df_gra.groupby(["cell_uid", "condition"])
        .agg(
            ring_area=("ring_area", "sum"),
            total_area=("granule_area", "sum"),
            pct_number=("is_ring", "mean"),
        )
        .reset_index()
    )
    df_ring["pct_area"] = 100 * df_ring["ring_area"] / df_ring["total_area"]
    df_ring["pct_number"] *= 100
    return df_ring


def cell_table_for_marker(df_cell: pd.DataFrame, marker: str) -> pd.DataFrame:
    """Per-cell rows for one marker, excluding samples without that channel."""
    if not len(df_cell):
        return df_cell
    df_marker = df_cell.query("marker == @marker")
    if marker == "dnd":
        df_marker = df_marker[df_marker["date"] != cfg.NO_DND_DATE]
    return df_marker


def stat_datasets(df_ring: pd.DataFrame, df_cell: pd.DataFrame):
    """(source_table, marker, measurement, data) tuples to test between conditions."""
    datasets = []
    if len(df_ring):
        for measurement in ["pct_area", "pct_number"]:
            datasets.append(
                ("gra_edge_granule_percentage", "gra", measurement, df_ring)
            )
    for marker in cfg.MARKERS:
        df_marker = cell_table_for_marker(df_cell, marker)
        for measurement in cfg.CELL_MEASUREMENTS:
            datasets.append(("cell_measurements", marker, measurement, df_marker))
    return datasets


def representative_cells(df_ring: pd.DataFrame, df_cell: pd.DataFrame) -> dict:
    """Per measurement/marker/condition: cell UIDs between the configured quantiles.

    Cells are sorted by distance to the condition median (closest first).
    """
    q_low, q_high = cfg.REPRESENTATIVE_Q_LOW, cfg.REPRESENTATIVE_Q_HIGH
    result = {"quantiles": {"low": float(q_low), "high": float(q_high)}}
    for measurement in cfg.REPRESENTATIVE_MEASUREMENTS:
        datasets = {}
        if measurement in df_ring.columns:
            datasets["gra"] = df_ring
        elif measurement in df_cell.columns:
            for marker in cfg.MARKERS:
                datasets[marker] = cell_table_for_marker(df_cell, marker)
        else:
            logger(f"Representative measurement '{measurement}' not found, skipping.")
            continue

        result[measurement] = {}
        for marker, df in datasets.items():
            by_condition = {}
            present = set(df["condition"])
            conditions = [c for c in cfg.CONDITION_ORDER if c in present]
            conditions += sorted(present - set(conditions))
            for condition in conditions:
                d = df.loc[df["condition"] == condition, ["cell_uid", measurement]]
                d = d.dropna(subset=[measurement])
                if not len(d):
                    continue
                values = d[measurement]
                lo, hi = values.quantile([q_low, q_high])
                median = values.median()
                selected = d[values.between(lo, hi)].assign(
                    dist=lambda x: (x[measurement] - median).abs()
                )
                selected = selected.sort_values("dist")
                by_condition[condition] = {
                    "range": [float(lo), float(hi)],
                    "median": float(median),
                    "n_cells": int(len(d)),
                    "cell_uids": [str(u) for u in selected["cell_uid"]],
                }
                logger(
                    f"Representative {measurement} ({marker}, {condition}): "
                    f"{len(selected)}/{len(d)} cells in [{lo:.3g}, {hi:.3g}]"
                )
            result[measurement][marker] = by_condition
    return result
