import numpy as np
from pathlib import Path
from PIL import Image
import tifffile as tiff
import scipy.ndimage as ndi
from skimage.measure import label, regionprops
from tifffile import TiffFile
from time import time
import re
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)


def make_progress():
    """Simple progress bar: spinner, description, bar, n/N, elapsed, ETA."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
    )


def lsm_pixel_size(path):
    """Return pixel size in microns, asserting square pixels."""
    with TiffFile(path) as tif:
        m = tif.lsm_metadata
        x, y = m["VoxelSizeX"] * 1e6, m["VoxelSizeY"] * 1e6
    assert abs(x - y) < 1e-9, f"non-square pixels: {x} != {y}"
    return x


def upsampling(image, scale_factor):
    """
    Fast vectorized upsampling of a 2D image using NumPy.

    Parameters:
    -----------
    image : numpy.ndarray
        Input 2D image array
    scale_factor : int
        Factor by which to scale the image

    Returns:
    --------
    numpy.ndarray
        Upsampled image
    """
    if image.ndim != 2:
        raise ValueError("Input image must be 2D")

    # Repeat each row scale_factor times
    upsampled = np.repeat(image, scale_factor, axis=0)
    # Repeat each column scale_factor times
    upsampled = np.repeat(upsampled, scale_factor, axis=1)

    return upsampled


def preprocess(image_data, upsample_factor=3, final_size=450, verbose=False):
    """
    Process the image data by upsampling and saving it.

    :param final_size:
    :param image_data: The image data to process.
    :param upsample_factor: The factor by which to upscale the image.
    :return: None
    """
    if not isinstance(image_data, np.ndarray):
        raise ValueError("Image data must be a numpy array.")

    if image_data.ndim != 2:
        raise ValueError("Image data must be 2D.")

    if image_data.shape[0] == image_data.shape[1]:
        if image_data.shape[0] < final_size:
            # If the image is smaller than the final size, pad it
            padding_total = final_size - image_data.shape[0]
            padding_x = padding_total // 2
            padding_y = padding_x if padding_x * 2 == padding_total else padding_x + 1

            image_padded = np.pad(image_data, (padding_x, padding_y), mode="edge")

            if image_padded.shape[0] < final_size:
                # If padding still results in a size smaller than final_size, raise an error
                raise ValueError(
                    f"Image data is too small after padding: {image_padded.shape}."
                )
        elif image_data.shape[0] > final_size:
            # If the image is larger than or equal to the final size, crop it
            start = (image_data.shape[0] - final_size) // 2
            end = start + final_size
            image_padded = image_data[start:end, start:end]

            if verbose:
                print(
                    f"Cropping image to final size: {final_size}x{final_size} from original size: {image_data.shape}"
                )
        elif image_data.shape[0] == final_size:
            # If the image is already the correct size, no padding or cropping needed
            image_padded = image_data
            if verbose:
                print(
                    f"Image is already at final size: {final_size}x{final_size}. No processing needed."
                )
    else:
        raise ValueError(f"Image data must be square but has shape {image_data.shape}.")

    # Upsample the image
    upsampled_image = upsampling(image_padded, upsample_factor)

    # Set range to [0, 255] for uint8 images
    if upsampled_image.dtype != np.uint8:
        upsampled_image = (
            (upsampled_image - upsampled_image.min())
            / (upsampled_image.max() - upsampled_image.min())
            * 255
        )
        upsampled_image = upsampled_image.astype(np.uint8)

    return upsampled_image


def imread(path) -> np.ndarray:
    """Read an image from a given path.
    Args:
        path (Path): Path to the image file.

    Returns:
        np.ndarray: Image data as a numpy array.
    """
    if not isinstance(path, Path):
        path = Path(path)
    if not path.is_file():
        raise ValueError("Path is not a file.")

    if path.suffix.lower() == ".tif" or path.suffix.lower() == ".tiff":
        return tiff.imread(path)
    elif path.suffix.lower() in [".png", ".jpg", ".jpeg", ".bmp", ".gif"]:
        with Image.open(path) as img:
            return np.array(img)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def normalize(image, percent_saturation=0.005, bit_depth=16):
    max_pixel_value = np.percentile(image, 100 - percent_saturation)
    img_normalized = np.clip(image / max_pixel_value, 0, 1)

    img_normalized = img_normalized * ((2**bit_depth) - 2)

    if bit_depth <= 8:
        return img_normalized.astype(np.uint8)
    elif 8 <= bit_depth <= 16:
        return img_normalized.astype(np.uint16)
    else:
        return img_normalized.astype(np.float32)


def select_center_object(segmentation):
    if isinstance(segmentation, np.ndarray):
        labeled = label(segmentation)
        regions = regionprops(labeled)
        if len(regions) == 0:
            return segmentation
        center = np.array(segmentation.shape) // 2
        distances = [np.linalg.norm(np.array(r.centroid) - center) for r in regions]
        closest_region = regions[np.argmin(distances)]
        selected_mask = (labeled == closest_region.label).astype(int)
        return selected_mask


def get_ring_mask(cell_mask, thickness=2, pixel_size=1.0):
    """Calculates membrane mask from cell mask as a 'Ring'"""
    outside_dist = ndi.distance_transform_edt(cell_mask == 0) * pixel_size
    inside_dist = ndi.distance_transform_edt(cell_mask > 0) * pixel_size
    inside_mask = inside_dist <= (thickness / 2)
    outside_mask = outside_dist <= (thickness / 2)
    return (inside_mask & outside_mask).astype(int)


def confine_mask_to_cell(mask, cell_mask):
    """Confines a mask to the area defined by the cell mask."""
    return mask * cell_mask


def extract_date(s: str) -> str:
    m = re.search(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)", s)
    return m.group(1)


_LOG_DICT = {}


def logger(message, verbose=False):
    """Log message under exact timestamp, and optionally print it."""
    if verbose:
        print(message)

    _LOG_DICT[time()] = message


def save_log(log_path, verbose=True):
    with open(log_path, "w") as f:
        log_items = sorted(_LOG_DICT.items())
        for timestamp, message in log_items:
            f.write(f"{timestamp}: {message}\n")
            if verbose:
                print(f"{timestamp}: {message}")


def select_center_slice(image_stack, axis=0):
    """Take the axial slice closest to the center of the image stack."""
    n_slices = image_stack.shape[axis]
    return np.take(image_stack, n_slices // 2, axis=axis)
