"""Project configuration: paths, analysis parameters and plot settings."""

from pathlib import Path

import numpy as np
from utils import select_center_slice

######## Paths #########
# ROOT = Path("/Volumes/Kur/paper_data_sorted/ALFAtag/19xALFAtag_confo_KT/all_data")
ROOT = Path("/Users/icb_remote/Documents/JW/py/data/ePGCs_TMD-tdrd7a/")
OUTPUT_DIR = Path(__file__).parent / "output"
MODELS_DIR = Path("/Users/icb_remote/Documents/JW/py/packages/gamgee/models/msam/")

######## Project variables #########
RECOMPUTE_MASKS = False
PROJECTION_FUNCTION = np.max  # np.mean, np.max, np.median, select_center_slice
MEMBRANE_THICKNESS = 0.8  # micrometers, for cell mask expansion
PIXEL_SIZE = 6.5 / 63  # micrometers, for cell mask expansion
DOG_SIGMA = 1.5  # PSF sigma in pixels, for DoG spot filter
MAD_K = 5.0  # MAD threshold multiplier, calibrate on negative controls
MIN_SPOT_AREA = 4  # drop sub-PSF-sized survivors
CAMERA_OFFSET = 0.0  # camera baseline in ADU, from a dark frame
STABILIZE_INTENSITY = False  # Anscombe variance-stabilizing transform
USE_MAD_MASKS = True  # Switch between MAD and mSAM masks for spot detection
MASK_METHOD = "MAD" if USE_MAD_MASKS else "mSAM"

# Samples from this date have only GRA + NLS channels (no DND)
NO_DND_DATE = "2025-09-15"

######## Statistics #########
MIN_N_STATS = 8  # scipy.stats.normaltest requires at least 8 samples

######## Plotting #########
MARKERS = ["gra", "dnd"]
CONDITION_ORDER = ["CTRL", "KD", "TMD"]
COLOR_PALETTE = {
    "CTRL": "#878787",
    "KD": "#8a38a6",
    "TMD": "#1b7837",
}
CELL_MEASUREMENTS = {
    "mean_ring_intensity": "Mean ring",
    "mean_cell_intensity": "Mean cell",
    "sum_ring_and_granule_intensity": "Sum ring ∩ granule",
    "rel_mean_ring_intensity_to_cell": "Ring / cell",
    "rel_mean_ring_intensity_to_center": "Ring / center",
    "rel_mean_ring_intensity_granule_over_cell_intensities": "Raw ring / NLS ring",
}

####### Representative images settings ############
REPRESENTATIVE_MEASUREMENTS = ["pct_area"]
REPRESENTATIVE_Q_LOW = 0.4
REPRESENTATIVE_Q_HIGH = 0.6


PAPER_STYLE = {
    "font.size": 6,  # default text
    "axes.titlesize": 8,  # subplot titles
    "axes.labelsize": 6,  # x/y axis labels
    "xtick.labelsize": 6,  # x tick labels
    "ytick.labelsize": 6,  # y tick labels
    "legend.fontsize": 6,  # legend
    "figure.titlesize": 8,  # suptitle
}
FIGURE_DPI = 300
CONTACT_SHEET_DPI = 100  # 82x3 panel QC sheet; 300 dpi took ~10 s and 54 MB
