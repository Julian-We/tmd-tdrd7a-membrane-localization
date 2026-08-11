import tifffile as tiff
from pathlib import Path
from segmenter import SegmentationModel
from skimage.measure import label
import numpy as np
from utils import get_ring_mask

# root = Path("/Volumes/Kur/paper_data_sorted/ALFAtag/19xALFAtag_confo_KT/all_data")
root = Path("/Users/icb_remote/Documents/JW/py/data/ePGCs_TMD-tdrd7a/")
output_dir = Path(__file__).parent / "output"
output_dir.mkdir(exist_ok=True, parents=True)

list_of_samples = [
    p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")
]

_MODELS_DIR = Path("/Users/icb_remote/Documents/JW/py/packages/gamgee/models/msam/")

######## Project variables #########
recompute_masks = False
projection_function = np.max  # np.mean, np.max, np.median
membrane_thickness = 3  # micrometers, for cell mask expansion
pixel_size = 6.5 / 63  # micrometers, for cell mask expansion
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

# sm_g = None
sm_g = SegmentationModel(
    path=Path(
        "/Users/icb_remote/Documents/JW/py/packages/gamgee/models/msam/sam_granules_refined_up3_35416497/"
    ),
    model_type="vit_l_lm",
    upsampling_factor=3,
)


for sample_dir in list_of_samples:
    print(f"Processing sample: {sample_dir.name}")
    raw_img_dir = sample_dir / "original_raw"
    raw_img_path = next(raw_img_dir.glob("*.tif"), None)
    mask_dir = sample_dir / "masks"
    images_dir = sample_dir / "images"
    for dir_path in [mask_dir, images_dir]:
        dir_path.mkdir(exist_ok=True, parents=True)

    img_nls, img_gra, img_dnd = tiff.imread(raw_img_path)

    if recompute_masks:
        seg_nucleus = label(sm_nucleus.segment(img_nls))
        seg_cell = label(sm_cell.segment(img_nls))
        seg_gra = label(sm_g.segment(img_gra))
        seg_dnd = label(sm_g.segment(img_dnd))

        tiff.imwrite(mask_dir / "nucleus.tif", seg_nucleus)
        tiff.imwrite(mask_dir / "cell.tif", seg_cell)
        tiff.imwrite(mask_dir / "gra.tif", seg_gra)
        tiff.imwrite(mask_dir / "dnd.tif", seg_dnd)
    else:
        seg_nucleus = label(tiff.imread(mask_dir / "nucleus.tif"))
        seg_cell = label(tiff.imread(mask_dir / "cell.tif"))
        seg_gra = label(tiff.imread(mask_dir / "gra.tif"))
        seg_dnd = label(tiff.imread(mask_dir / "dnd.tif"))

    seg_cell_ring = get_ring_mask(
        seg_cell, thickness=membrane_thickness, pixel_size=pixel_size
    )
