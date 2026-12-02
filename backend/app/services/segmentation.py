"""Classical (non-ML) road damage segmentation.

Cracks are thin dark lines (found with a black-hat transform).
Potholes are large, sharp-edged regions much darker than the road surface.
"""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

CRACK_COLOR_BGR = (0, 0, 255)  # red
POTHOLE_COLOR_BGR = (0, 255, 255)  # yellow


@dataclass(frozen=True)
class SegmentationParams:
    """All tunable settings in one place, so nothing is hard-coded in the logic."""

    max_side: int = 800  # resize so the longest side is this many pixels
    blur_kernel: int = 5  # must be odd
    crack_kernel: int = 15  # dark features thinner than this count as cracks
    pothole_min_drop: int = 40  # pothole must be this much darker than the road
    rim_dark_ratio: float = 0.6  # a "dark rim" is darker than this x median brightness
    rim_min_thickness: int = 5  # rims thinner than this (cracks) are ignored
    rim_max_cells: int = 30  # an outline enclosing more cells is a crack network
    min_contrast: int = 25  # ignore dark features fainter than this
    min_crack_area: int = 80  # pixels; smaller specks are noise
    min_pothole_area_ratio: float = 0.01  # pothole must cover >= 1% of the image
    min_pothole_solidity: float = 0.6  # 1.0 = perfectly blob-like, low = stringy
    min_pothole_fill: float = 0.5  # share of the outline that must be solid, not holes
    min_edge_sharpness: float = 0.9  # sharp rim = pothole, soft edge = shadow (0 = off)
    overlay_alpha: float = 0.4  # strength of the coloured overlay

    def __post_init__(self):
        if self.max_side < 1:
            raise ValueError("max_side must be at least 1.")
        if self.blur_kernel < 1 or self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel must be an odd number.")
        if self.crack_kernel < 1:
            raise ValueError("crack_kernel must be at least 1.")
        if not 0 <= self.overlay_alpha <= 1:
            raise ValueError("overlay_alpha must be between 0 and 1.")
        if not 0 <= self.min_pothole_area_ratio <= 1:
            raise ValueError("min_pothole_area_ratio must be between 0 and 1.")
        if not 0 <= self.min_pothole_solidity <= 1:
            raise ValueError("min_pothole_solidity must be between 0 and 1.")
        if not 0 <= self.min_pothole_fill <= 1:
            raise ValueError("min_pothole_fill must be between 0 and 1.")
        if self.min_edge_sharpness < 0:
            raise ValueError("min_edge_sharpness must not be negative.")
        if not 0 < self.rim_dark_ratio <= 1:
            raise ValueError("rim_dark_ratio must be between 0 and 1.")
        if self.rim_min_thickness < 1:
            raise ValueError("rim_min_thickness must be at least 1.")
        if self.rim_max_cells < 0:
            raise ValueError("rim_max_cells must not be negative.")


@dataclass(frozen=True)
class SegmentationResult:
    crack_mask: np.ndarray
    pothole_mask: np.ndarray
    overlay: np.ndarray
    crack_percent: float
    pothole_percent: float


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def segment_road_damage(
    image: np.ndarray, params: SegmentationParams | None = None
) -> SegmentationResult:
    """Detect cracks and potholes in a BGR colour image."""
    params = params or SegmentationParams()
    _validate_image(image)

    resized = _resize(image, params.max_side)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (params.blur_kernel, params.blur_kernel), 0)

    pothole_mask = _detect_potholes(blurred, gray, params)
    crack_mask = _detect_cracks(blurred, params)
    crack_mask[pothole_mask > 0] = 0  # never count a pixel twice

    total_pixels = blurred.size
    return SegmentationResult(
        crack_mask=crack_mask,
        pothole_mask=pothole_mask,
        overlay=_make_overlay(resized, crack_mask, pothole_mask, params.overlay_alpha),
        crack_percent=100 * np.count_nonzero(crack_mask) / total_pixels,
        pothole_percent=100 * np.count_nonzero(pothole_mask) / total_pixels,
    )


# ---------------------------------------------------------------------------
# Detection steps
# ---------------------------------------------------------------------------
def _detect_potholes(
    blurred: np.ndarray, gray: np.ndarray, params: SegmentationParams
) -> np.ndarray:
    darker_than_road = _clean(_dark_region_mask(blurred, params.pothole_min_drop), 7)
    inside_dark_rim = _rim_enclosed_mask(blurred, params)
    candidates = cv2.bitwise_or(darker_than_road, inside_dark_rim)
    blobs = _keep_blob_shapes(
        candidates,
        min_area=params.min_pothole_area_ratio * blurred.size,
        min_solidity=params.min_pothole_solidity,
        min_fill=params.min_pothole_fill,
    )
    return _keep_sharp_regions(blobs, gray, params.min_edge_sharpness)


def _detect_cracks(blurred: np.ndarray, params: SegmentationParams) -> np.ndarray:
    candidates = _clean(
        _dark_feature_mask(blurred, params.crack_kernel, params.min_contrast), 3
    )
    return _remove_small_regions(candidates, params.min_crack_area)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
@lru_cache(maxsize=16)
def _ellipse_kernel(size: int) -> np.ndarray:
    """Structuring elements are rebuilt on every call otherwise, so cache them."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _validate_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image is empty or not a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a 3-channel colour image (height x width x 3).")


def _resize(image: np.ndarray, max_side: int) -> np.ndarray:
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return image
    new_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(image, new_size, interpolation=cv2.INTER_AREA)


def _median_uint8(gray: np.ndarray) -> float:
    """Exact median of an 8-bit image via its histogram (no full sort needed)."""
    cumulative = np.cumsum(np.bincount(gray.ravel(), minlength=256))
    n = gray.size
    lower = np.searchsorted(cumulative, (n - 1) // 2 + 1)
    upper = np.searchsorted(cumulative, n // 2 + 1)
    return (float(lower) + float(upper)) / 2


def _dark_region_mask(gray: np.ndarray, min_drop: int) -> np.ndarray:
    """Mark pixels much darker than the typical (median) road brightness."""
    return (gray < _median_uint8(gray) - min_drop).astype(np.uint8) * 255


def _rim_enclosed_mask(blurred: np.ndarray, params: SegmentationParams) -> np.ndarray:
    """Fill the area inside a thick, very dark outline (the rim of a pothole).

    Thin dark lines (cracks) are removed first. An outline that encloses many
    separate cells is a crack network, not a pothole rim, so it is not filled.
    """
    level = _median_uint8(blurred) * params.rim_dark_ratio
    dark = (blurred < level).astype(np.uint8) * 255
    thick = cv2.morphologyEx(
        dark, cv2.MORPH_OPEN, _ellipse_kernel(params.rim_min_thickness)
    )
    gap = int(0.055 * max(blurred.shape)) | 1  # close gaps in the rim (odd size)
    closed = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, _ellipse_kernel(gap))

    contours, hierarchy = cv2.findContours(
        closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    min_cell_area = 0.002 * blurred.size
    filled = np.zeros_like(closed)
    if hierarchy is None:
        return filled
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] != -1:  # this contour is a hole, not an outline
            continue
        cells = sum(
            1
            for child, info in enumerate(hierarchy[0])
            if info[3] == index and cv2.contourArea(contours[child]) >= min_cell_area
        )
        if cells <= params.rim_max_cells:
            cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)
    return filled


def _dark_feature_mask(
    gray: np.ndarray, kernel_size: int, min_contrast: int
) -> np.ndarray:
    """Mark dark features thinner than the kernel (black-hat + Otsu)."""
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, _ellipse_kernel(kernel_size))
    otsu_value, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cutoff = max(otsu_value, min_contrast)  # floor stops clean roads being flagged
    _, mask = cv2.threshold(blackhat, cutoff, 255, cv2.THRESH_BINARY)
    return mask


def _clean(mask: np.ndarray, kernel_size: int) -> np.ndarray:
    kernel = _ellipse_kernel(kernel_size)
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)  # removes specks
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)  # fills small gaps


def _keep_blob_shapes(
    mask: np.ndarray, min_area: float, min_solidity: float, min_fill: float
) -> np.ndarray:
    """Keep only large, compact, solid regions.

    solidity = area / convex hull area (blob-like, not stringy).
    fill = solid pixels / enclosed area (rejects networks of thin lines that
    merely enclose a lot of empty space).
    """
    result = np.zeros_like(mask)
    contours, hierarchy = cv2.findContours(
        mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return result
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] != -1:  # a hole inside another region
            continue
        enclosed = cv2.contourArea(contour)
        if enclosed < min_area:  # cheap check first
            continue
        holes = sum(
            cv2.contourArea(contours[child])
            for child, info in enumerate(hierarchy[0])
            if info[3] == index
        )
        if (enclosed - holes) / enclosed < min_fill:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area > 0 and enclosed / hull_area >= min_solidity:
            cv2.drawContours(result, [contour], -1, 255, thickness=cv2.FILLED)
    return result


def _keep_sharp_regions(
    mask: np.ndarray, gray: np.ndarray, min_sharpness: float
) -> np.ndarray:
    """Drop regions whose edge is soft, such as shadows.

    A pothole has a crisp rim. A shadow fades out gradually. Sharpness is the
    mean brightness gradient along the region's edge divided by the image's
    median brightness, so it does not depend on how bright the photo is.
    """
    if min_sharpness <= 0 or not mask.any():
        return mask
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    gradient = np.hypot(
        cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    )
    gradient /= max(_median_uint8(gray), 1.0)

    kernel = _ellipse_kernel(5)
    count, labels = cv2.connectedComponents(mask)
    result = np.zeros_like(mask)
    for label in range(1, count):
        region = (labels == label).astype(np.uint8) * 255
        edge = cv2.subtract(cv2.dilate(region, kernel), cv2.erode(region, kernel)) > 0
        edge[:6, :] = edge[-6:, :] = False  # the picture frame is not a real edge
        edge[:, :6] = edge[:, -6:] = False
        if not edge.any() or gradient[edge].mean() >= min_sharpness:
            result[labels == label] = 255
    return result


def _remove_small_regions(mask: np.ndarray, min_area: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lookup = np.zeros(count, dtype=np.uint8)  # label -> 0 or 255
    lookup[1:] = np.where(stats[1:, cv2.CC_STAT_AREA] >= min_area, 255, 0)
    return lookup[labels]


def _make_overlay(
    image: np.ndarray, crack_mask: np.ndarray, pothole_mask: np.ndarray, alpha: float
) -> np.ndarray:
    layer = image.copy()
    layer[crack_mask > 0] = CRACK_COLOR_BGR
    layer[pothole_mask > 0] = POTHOLE_COLOR_BGR
    return cv2.addWeighted(image, 1 - alpha, layer, alpha, 0)
