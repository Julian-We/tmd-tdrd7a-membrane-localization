import tifffile as tiff
from pathlib import Path
from segmenter import SegmentationModel
from skimage.measure import label
import numpy as np
from utils import get_ring_mask, select_center_object, logger, extract_date, save_log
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

_MODELS_DIR = Path("/Users/icb_remote/Documents/JW/py/packages/gamgee/models/msam/")
logger(f"Models directory: {_MODELS_DIR}")

######## Project variables #########
recompute_masks = True
projection_function = np.max  # np.mean, np.max, np.median
membrane_thickness = 1  # micrometers, for cell mask expansion
pixel_size = 6.5 / 63  # micrometers, for cell mask expansion
dog_sigma = 1.5  # PSF sigma in pixels, for DoG spot filter
mad_k = 5.0  # MAD threshold multiplier, calibrate on negative controls
min_spot_area = 4  # drop sub-PSF-sized survivors
camera_offset = 0.0  # camera baseline in ADU, from a dark frame
stabilize_intensity = False  # Anscombe variance-stabilizing transform
###################################

# sm = SegmentationModel(path=None, model_type="vit_l_lm", upsampling_factor=1)
# sm = None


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

fig_contanct_sheet, ax_contact_sheet = plt.subplots(
    len(list_of_samples), 3, figsize=(9, len(list_of_samples) * 3)
)

results = []
for sample_dir, ax in zip(list_of_samples, ax_contact_sheet):
    logger(f"Processing sample: {sample_dir.name}")
    sample_dirname = str(sample_dir.name.lower())
    condition = None
    if "mo27" in sample_dirname and "tmd" not in sample_dirname:
        condition = "KD"
    elif "mo27" in sample_dirname and "tmd" in sample_dirname:
        condition = "TMD"
    elif "mo1" in sample_dirname and "tmd" not in sample_dirname:
        condition = "CTRL"
    else:
        save_log(output_dir / "processing.log", verbose=True)
        raise ValueError(f"Unknown condition for sample: {sample_dir.name}")

    logger(f"Assigned condition: {condition}")
    date = extract_date(sample_dir.name)

    cell_uid, pathname = sample_dir.name.split("__", 1)
    raw_img_dir = sample_dir / "original_raw"
    raw_img_path = next(raw_img_dir.glob("*.tif"), None)
    mask_dir = sample_dir / "masks"
    images_dir = sample_dir / "images"
    for dir_path in [mask_dir, images_dir]:
        dir_path.mkdir(exist_ok=True, parents=True)

    img_projected = projection_function(tiff.imread(raw_img_path), axis=0)

    if date == "2025-09-15":
        img_gra, img_nls = img_projected
        img_dnd = np.zeros_like(img_nls, dtype=np.float32)
    else:
        img_nls, img_gra, img_dnd = img_projected

    if recompute_masks:
        seg_nucleus = label(sm_nucleus.segment(img_nls))
        seg_cell = label(sm_cell.segment(img_nls))
        seg_gra = label(sm_g.segment(img_gra))
        seg_dnd = label(sm_g.segment(img_dnd))
        seg_background = np.zeros_like(seg_nucleus, dtype=np.uint8)
        seg_background[seg_cell == 0] = 1

        tiff.imwrite(mask_dir / "nucleus.tif", seg_nucleus)
        tiff.imwrite(mask_dir / "cell.tif", label(select_center_object(seg_cell)))
        tiff.imwrite(mask_dir / "gra.tif", seg_gra)
        tiff.imwrite(mask_dir / "dnd.tif", seg_dnd)
        tiff.imwrite(mask_dir / "background.tif", label(seg_background))
    else:
        seg_nucleus = label(tiff.imread(mask_dir / "nucleus.tif"))
        seg_cell = label(tiff.imread(mask_dir / "cell.tif"))
        seg_gra = label(tiff.imread(mask_dir / "gra.tif"))
        seg_dnd = label(tiff.imread(mask_dir / "dnd.tif"))
        seg_background = label(tiff.imread(mask_dir / "background.tif"))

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
    ax[1].set_title("GRA")
    ax[2].imshow(img_dnd, cmap="gray")
    ax[2].set_title("DND")
    ax[0].axis("off")
    ax[1].axis("off")
    ax[2].axis("off")

    # Normalize images to nls
    cell_mean_nls = np.mean(img_nls[seg_cell > 0])
    img_gra_normalized = img_gra / cell_mean_nls
    img_dnd_normalized = img_dnd / cell_mean_nls

    for intensity_image, raw_image, name in zip(
        [img_gra_normalized, img_dnd_normalized],
        [img_gra, img_dnd],
        ["gra", "dnd"],
    ):
        shape = intensity_image.shape

        spot_labels, n_spots, spot_threshold = segment_spots(
            raw_image,
            sigma=dog_sigma,
            k=mad_k,
            min_area=min_spot_area,
            offset=camera_offset,
            stabilize=stabilize_intensity,
        )

        thresholded_mask = spot_labels > 0
        if name == "gra":
            ax[1].contour(thresholded_mask, colors="y", linewidths=0.5)
        else:
            ax[2].contour(thresholded_mask, colors="y", linewidths=0.5)

        for x_pos in range(shape[0]):
            for y_pos in range(shape[1]):
                if not seg_cell[x_pos, y_pos] > 0:
                    continue  # Skip pixels outside the cell mask
                if not thresholded_mask[x_pos, y_pos]:
                    continue  # Skip pixels below the threshold

                pixel_measurements = {
                    "cell_uid": cell_uid,
                    "condition": condition,
                    "marker": name,
                    "distance_from_cell": distance_from_cell[x_pos, y_pos],
                    "intensity": intensity_image[x_pos, y_pos],
                    "is_ring": seg_cell_ring[x_pos, y_pos] > 0,
                }
                results.append(pixel_measurements)
plt.savefig(output_dir / "contact_sheet.png", dpi=300)
plt.close(fig_contanct_sheet)


df = pd.DataFrame(results)
print(df.head())


fig_kde, ax_kde = plt.subplots(figsize=(6, 4))
sns.kdeplot(
    data=df.query("marker == 'gra'"),
    x="distance_from_cell",
    ax=ax_kde,
    fill=True,
    common_norm=False,
    alpha=0.5,
)
plt.savefig(output_dir / "gra_distance_kde.png", dpi=300)
