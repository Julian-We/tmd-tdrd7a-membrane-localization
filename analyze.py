import re
from time import time
import tifffile as tiff
from pathlib import Path
from segmenter import SegmentationModel
from skimage.measure import label, regionprops
import numpy as np
from utils import (
    get_ring_mask,
    select_center_object,
    logger,
    extract_date,
    save_log,
    select_center_slice,
)
from filtering import segment_spots
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# root = Path("/Volumes/Kur/paper_data_sorted/ALFAtag/19xALFAtag_confo_KT/all_data")
root = Path("/Users/icb_remote/Documents/JW/py/data/ePGCs_TMD-tdrd7a/")
logger(f"Root directory: {root}")
output_dir = Path(__file__).parent / "output"
logger(f"Output directory: {output_dir}")
output_dir.mkdir(exist_ok=True, parents=True)

list_of_samples = [
    p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
]
logger(f"Found {len(list_of_samples)} samples to process.")
run_start_time = time()

_MODELS_DIR = Path("/Users/icb_remote/Documents/JW/py/packages/gamgee/models/msam/")
logger(f"Models directory: {_MODELS_DIR}")

######## Project variables #########
recompute_masks = False
projection_function = select_center_slice  # np.max  # np.mean, np.max, np.median
membrane_thickness = 0.8  # micrometers, for cell mask expansion
pixel_size = 6.5 / 63  # micrometers, for cell mask expansion
dog_sigma = 1.5  # PSF sigma in pixels, for DoG spot filter
mad_k = 5.0  # MAD threshold multiplier, calibrate on negative controls
min_spot_area = 4  # drop sub-PSF-sized survivors
camera_offset = 0.0  # camera baseline in ADU, from a dark frame
stabilize_intensity = False  # Anscombe variance-stabilizing transform
use_mad_masks = True  # Switch between MAD and mSAM masks for spot detection
###################################
mask_method = "MAD" if use_mad_masks else "mSAM"
logger(f"Granule mask method: {mask_method}")

# sm = SegmentationModel(path=None, model_type="vit_l_lm", upsampling_factor=1)
# sm = None

if recompute_masks:
    logger("Recomputing masks for all samples.")

    sm_nucleus = SegmentationModel(
        path=_MODELS_DIR / "sam_large_blobs_up1_39588443",
        # dict(path="/Users/julian/local_files/microSAM/sam_large_blobs_up1_35560455",
        model_type="vit_l_lm",
        friendly_name="µSAM Nucleus (NLS) model",
        cell_compartment="nucleus",
        upsampling_factor=1,
    )
    sm_cell = SegmentationModel(
        path=_MODELS_DIR / "sam_large_blobs_up1_39680278",
        # dict(path="/Users/julian/local_files/microSAM/sam_large_blobs_up1_35560456",
        model_type="vit_l_lm",
        friendly_name="µSAM Cell (NLS) model",
        cell_compartment="cell",
        upsampling_factor=1,
    )
    sm_g = SegmentationModel(
        path=_MODELS_DIR / "sam_granules_refined_up3_34917658",
        # dict(path="/Users/julian/local_files/microSAM/sam_granules_refined_up3_35416497",
        model_type="vit_l_lm",
        friendly_name="µSAM Granules model",
        cell_compartment="granules",
        upsampling_factor=3,
    )

else:
    logger("Using precomputed masks for all samples.")
    sm_nucleus = None
    sm_cell = None
    sm_g = None

fig_contanct_sheet, ax_contact_sheet = plt.subplots(
    len(list_of_samples), 3, figsize=(9, len(list_of_samples) * 3)
)

results_pixel = []
results_granules = []
results_cell = []
for sample_dir, ax in zip(list_of_samples, ax_contact_sheet):
    logger(f"Processing sample: {sample_dir.name}")
    sample_dirname = str(sample_dir.name.lower())
    # Match "mo1"/"mo27"/"tmd" as exact terms, not substrings, so e.g.
    # "mo10", "mo11", ... "mo19" don't get misclassified as "mo1".
    is_mo27 = re.search(r"(?<!\d)mo27(?!\d)", sample_dirname) is not None
    is_mo1 = re.search(r"(?<!\d)mo1(?!\d)", sample_dirname) is not None
    is_tmd = re.search(r"(?<!\d)tmd(?!\d)", sample_dirname) is not None

    condition = None
    if is_mo27 and not is_tmd:
        condition = "KD"
    elif is_mo27 and is_tmd:
        condition = "TMD"
    elif is_mo1 and not is_tmd:
        condition = "CTRL"
    else:
        # Note: mo1 + tmd is not a valid experimental condition.
        raise ValueError(f"Unknown condition for sample: {sample_dir.name}")

    logger(f"Assigned condition: {condition}")
    date = extract_date(sample_dir.name)

    cell_uid, pathname = sample_dir.name.split("__", 1)
    raw_img_dir = sample_dir / "original_raw"
    raw_img_path = next(raw_img_dir.glob("*.tif"), None)
    if raw_img_path is None:
        logger(f"ERROR: no raw .tif file found in {raw_img_dir}")
        raise FileNotFoundError(f"No raw .tif file found in {raw_img_dir}")
    logger(f"Raw image: {raw_img_path.name}")
    mask_dir = sample_dir / "masks"
    images_dir = sample_dir / "images"
    for dir_path in [mask_dir, images_dir]:
        dir_path.mkdir(exist_ok=True, parents=True)

    img_projected = projection_function(tiff.imread(raw_img_path), axis=0)
    logger(f"Projected image shape: {img_projected.shape}")

    if date == "2025-09-15":
        img_gra, img_nls = img_projected
        img_dnd = np.zeros_like(img_nls, dtype=np.float32)
    else:
        img_nls, img_gra, img_dnd = img_projected

    if recompute_masks:
        seg_nucleus = label(sm_nucleus.segment(img_nls))
        seg_cell = label(select_center_object(label(sm_cell.segment(img_nls))))
        seg_gra = label(sm_g.segment(img_gra))
        seg_dnd = label(sm_g.segment(img_dnd))
        seg_background = np.zeros_like(seg_nucleus, dtype=np.uint8)
        seg_background[seg_cell == 0] = 1

        tiff.imwrite(mask_dir / "nucleus.tif", seg_nucleus, imagej=True)
        tiff.imwrite(mask_dir / "cell.tif", seg_cell)
        tiff.imwrite(mask_dir / "gra.tif", seg_gra)
        tiff.imwrite(mask_dir / "dnd.tif", seg_dnd)
        tiff.imwrite(mask_dir / "background.tif", label(seg_background))
        logger(f"Computed and saved masks to {mask_dir}")
    else:
        seg_nucleus = label(tiff.imread(mask_dir / "nucleus.tif"))
        seg_cell = label(tiff.imread(mask_dir / "cell.tif"))
        seg_gra = label(tiff.imread(mask_dir / "gra.tif"))
        seg_dnd = label(tiff.imread(mask_dir / "dnd.tif"))
        seg_background = label(tiff.imread(mask_dir / "background.tif"))
        logger(f"Loaded precomputed masks from {mask_dir}")

    seg_cell_ring = get_ring_mask(
        seg_cell, thickness=membrane_thickness, pixel_size=pixel_size
    )
    distance_from_cell = ndi.distance_transform_edt(seg_cell > 0) * pixel_size

    ax[0].imshow(img_nls, cmap="gray")
    ax[0].contour(seg_cell, colors="r", linewidths=0.5)
    ax[0].contour(seg_nucleus, colors="b", linewidths=0.5)
    ax[0].contour(seg_cell_ring, colors="g", linewidths=0.5)
    ax[0].set_title("NLS")
    ax[1].imshow(img_gra, cmap="gray")
    ax[1].set_title(f"GRA ({mask_method})")
    ax[2].imshow(img_dnd, cmap="gray")
    ax[2].set_title(f"DND ({mask_method})")
    ax[0].axis("off")
    ax[1].axis("off")
    ax[2].axis("off")

    # Normalize images to nls
    cell_mean_nls = np.mean(img_nls[seg_cell > 0])
    logger(f"Cell mean NLS intensity (normalization factor): {cell_mean_nls:.4f}")
    img_gra_normalized = img_gra / cell_mean_nls
    img_dnd_normalized = img_dnd / cell_mean_nls

    for intensity_image, raw_image, name in zip(
        [img_gra_normalized, img_dnd_normalized],
        [img_gra, img_dnd],
        ["gra", "dnd"],
    ):
        shape = intensity_image.shape

        meta_data = {
            "cell_uid": cell_uid,
            "condition": condition,
            "marker": name,
        }
        if use_mad_masks:
            spot_labels, n_spots, spot_threshold = segment_spots(
                raw_image,
                sigma=dog_sigma,
                k=mad_k,
                min_area=min_spot_area,
                offset=camera_offset,
                stabilize=stabilize_intensity,
            )
            logger(
                f"{name}: MAD spot threshold={spot_threshold:.3f}, "
                f"raw spots detected={n_spots}"
            )
            thresholded_mask = spot_labels > 0
            labels = spot_labels
        else:
            if name == "gra":
                thresholded_mask = seg_gra > 0
                labels = seg_gra
            elif name == "dnd":
                thresholded_mask = seg_dnd > 0
                labels = seg_dnd
            else:
                raise ValueError(f"Unknown marker name: {name}")

        labels = np.where(seg_cell > 0, labels, 0)
        thresholded_mask = thresholded_mask & (seg_cell > 0)

        # Plot exactly the (cell-cropped) mask used for the measurements below
        contour_ax = ax[1] if name == "gra" else ax[2]
        contour_ax.contour(labels > 0, levels=[0.5], colors="y", linewidths=0.8)

        valid_mask = (seg_cell > 0) & thresholded_mask
        results_pixel.append(
            pd.DataFrame(
                {
                    "cell_uid": cell_uid,
                    "condition": condition,
                    "marker": name,
                    "distance_from_cell": distance_from_cell[valid_mask],
                    "intensity": intensity_image[valid_mask],
                    "is_ring": seg_cell_ring[valid_mask] > 0,
                }
            )
        )

        # Cell interior excluding the edge ring
        center_mask = (seg_cell > 0) & (seg_cell_ring == 0)
        results_cell.append(
            {
                "cell_uid": cell_uid,
                "condition": condition,
                "marker": name,
                "date": date,
                "mean_ring_intensity": np.mean(intensity_image[seg_cell_ring > 0]),
                "mean_cell_intensity": np.mean(intensity_image[seg_cell > 0]),
                "sum_ring_and_granule_intensity": np.sum(
                    intensity_image[(seg_cell_ring > 0) & (labels > 0)]
                ),
                "rel_mean_ring_intensity_to_cell": np.mean(
                    intensity_image[seg_cell_ring > 0]
                )
                / np.mean(intensity_image[seg_cell > 0]),
                "rel_mean_ring_intensity_to_center": np.mean(
                    intensity_image[seg_cell_ring > 0]
                )
                / np.mean(intensity_image[center_mask]),
                # Raw granule-channel ring intensity over raw NLS ring intensity
                "rel_mean_ring_intensity_granule_over_cell_intensities": np.mean(
                    raw_image[seg_cell_ring > 0]
                )
                / np.mean(img_nls[seg_cell_ring > 0]),
            }
        )

        labels = label(labels)
        props = regionprops(labels, intensity_image=intensity_image)
        logger(
            f"{name}: {int(valid_mask.sum())} pixels above threshold within cell, "
            f"{len(props)} granules detected (cell {cell_uid})"
        )
        for region in props:
            label_ring_mask = seg_cell_ring[labels == region.label]
            granule_measurements = meta_data.copy()
            granule_measurements.update(
                {
                    "granule_id": region.label,
                    "granule_area": region.area * (pixel_size**2),
                    "granule_mean_intensity": region.intensity_mean,
                    "granule_centroid_x": region.centroid[1],
                    "granule_centroid_y": region.centroid[0],
                    "granule_distance_from_cell": distance_from_cell[
                        int(region.centroid[0]), int(region.centroid[1])
                    ],
                    "is_ring": bool(np.any(label_ring_mask > 0)),
                }
            )
            results_granules.append(granule_measurements)
contact_sheet_path = output_dir / f"contact_sheet_{mask_method}.png"
fig_contanct_sheet.suptitle(f"Granule masks: {mask_method}")
fig_contanct_sheet.savefig(contact_sheet_path, dpi=300)
plt.close(fig_contanct_sheet)
logger(f"Saved contact sheet to {contact_sheet_path}")


df = (
    pd.concat(results_pixel, ignore_index=True)
    if results_pixel
    else pd.DataFrame(
        columns=[
            "cell_uid",
            "condition",
            "marker",
            "distance_from_cell",
            "intensity",
            "is_ring",
        ]
    )
)
df_per_cell = df.groupby(["cell_uid", "condition", "marker"]).agg("mean").reset_index()
condition_counts = df.drop_duplicates("cell_uid")["condition"].value_counts().to_dict()
logger(f"Samples per condition: {condition_counts}")
logger(f"Total pixel measurements collected: {len(df)}")
logger(f"Saving pixel measurements to {output_dir / 'pixel_measurements.csv'}")

df.to_csv(output_dir / "pixel_measurements.csv", index=False)

df_granules = pd.DataFrame(results_granules)
logger(f"Total granule measurements collected: {len(df_granules)}")
logger(f"Saving granule measurements to {output_dir / 'granule_measurements.csv'}")
df_granules.to_csv(output_dir / "granule_measurements.csv", index=False)


fig_kde_pixels, ax_kde_pixels = plt.subplots(figsize=(6, 4))
sns.kdeplot(
    data=df_per_cell.query("marker == 'gra'"),
    x="distance_from_cell",
    hue="condition",
    ax=ax_kde_pixels,
    fill=True,
    common_norm=False,
    alpha=0.5,
)
fig_kde_pixels.suptitle(
    "Distance from GRA pixels to cell edge by condition and cell_uid"
)
plt.savefig(output_dir / "gra_distance_kde.png", dpi=300)
plt.close(fig_kde_pixels)
logger(f"Saved GRA pixel-distance KDE to {output_dir / 'gra_distance_kde.png'}")

fig_kde_granules, ax_kde_granules = plt.subplots(figsize=(6, 4))
sns.kdeplot(
    data=df_granules.query("marker == 'gra'"),
    x="granule_distance_from_cell",
    hue="condition",
    ax=ax_kde_granules,
    fill=True,
    common_norm=False,
    alpha=0.5,
)
fig_kde_granules.suptitle(
    "Distance from GRA granules to cell edge by condition and cell_uid"
)
plt.savefig(output_dir / "gra_granule_distance_kde.png", dpi=300)
plt.close(fig_kde_granules)
logger(
    f"Saved GRA granule-distance KDE to {output_dir / 'gra_granule_distance_kde.png'}"
)

# Percentage of GRA granules at the cell boundary (is_ring), per cell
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
df_ring.to_csv(output_dir / "gra_edge_granule_percentage.csv", index=False)

# Per-cell measurements (one row per cell and marker)
df_cell = pd.DataFrame(results_cell)
df_cell.to_csv(output_dir / "cell_measurements.csv", index=False)
logger(f"Saved per-cell measurements to {output_dir / 'cell_measurements.csv'}")

present_conditions = set(df_ring.get("condition", [])) | set(
    df_cell.get("condition", [])
)
condition_order = [c for c in ["CTRL", "KD", "TMD"] if c in present_conditions]
color_palette = dict(
    zip(condition_order, sns.color_palette(n_colors=len(condition_order)))
)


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


fig_ring, ax_ring = plt.subplots(1, 2, figsize=(8, 4))
for ax, col, ylabel in zip(
    ax_ring,
    ["pct_area", "pct_number"],
    ["Edge granules (% of area)", "Edge granules (% of number)"],
):
    if len(df_ring):
        strip_median_plot(df_ring, col, ax, condition_order, color_palette)
    ax.set_ylabel(ylabel)
fig_ring.suptitle("GRA granules at the cell boundary (per cell)")
fig_ring.tight_layout()
fig_ring.savefig(output_dir / "gra_edge_granule_percentage.png", dpi=300)
plt.close(fig_ring)
logger(
    f"Saved GRA edge-granule percentage plot to "
    f"{output_dir / 'gra_edge_granule_percentage.png'}"
)

cell_measurements = {
    "mean_ring_intensity": "Mean ring",
    "mean_cell_intensity": "Mean cell",
    "sum_ring_and_granule_intensity": "Sum ring ∩ granule",
    "rel_mean_ring_intensity_to_cell": "Ring / cell",
    "rel_mean_ring_intensity_to_center": "Ring / center",
    "rel_mean_ring_intensity_granule_over_cell_intensities": "Raw ring / NLS ring",
}
markers = ["gra", "dnd"]
fig_cell, ax_cell = plt.subplots(
    len(markers),
    len(cell_measurements),
    figsize=(2 * len(cell_measurements), 4 * len(markers)),
    squeeze=False,
)
for row, marker in enumerate(markers):
    df_marker = df_cell.query("marker == @marker") if len(df_cell) else df_cell
    if marker == "dnd" and len(df_marker):
        # 2025-09-15 samples have no DND channel (image filled with zeros)
        df_marker = df_marker.query("date != '2025-09-15'")
    for col, (measurement, title) in enumerate(cell_measurements.items()):
        ax = ax_cell[row, col]
        if len(df_marker):
            strip_median_plot(
                df_marker, measurement, ax, condition_order, color_palette
            )
        ax.set_title(f"{marker.upper()}: {title}")
        ax.set_ylabel(measurement, fontsize=7)
        ax.set_xlabel("")
fig_cell.suptitle("Per-cell measurements (NLS-normalized)")
fig_cell.tight_layout()
fig_cell.savefig(output_dir / "cell_measurements.png", dpi=300)
plt.close(fig_cell)
logger(f"Saved per-cell measurement plot to {output_dir / 'cell_measurements.png'}")

logger(
    f"Finished processing {len(list_of_samples)} samples in "
    f"{time() - run_start_time:.1f}s"
)
save_log(output_dir / "processing.txt", verbose=True)
