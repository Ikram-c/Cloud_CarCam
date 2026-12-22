"""Histogram-driven tone normalisation of accepted frames.

csbdeep's percentile normalisation maps a low and a high percentile to
black and white. Fixed percentiles suit one kind of lighting: they burn
out the scene in one frame and leave it murky in another. Here the
frame's luminance histogram picks them. Its median says which side the
bulk of the scene is on, and the clipping budget goes to the opposite
tail, which holds outliers rather than scene: headlights and lamps in a
dark frame, a few deep shadows in a bright or hazy one.
"""

from typing import Optional, Tuple

import cv2
import numpy as np

from .config import IlluminationConfig

GREY_LEVELS = 256
MAX_GREY = 255.0


def require_csbdeep():
    """Import csbdeep's normaliser, explaining how to get it.

    Returns:
        Callable: ``csbdeep.utils.normalize_mi_ma``.

    Raises:
        ImportError: If csbdeep is not installed.
    """
    try:
        from csbdeep.utils import normalize_mi_ma
    except ImportError as e:
        raise ImportError(
            "illumination.normalize_output needs csbdeep: install it with "
            "'pip install csbdeep', or set normalize_output to false"
        ) from e
    return normalize_mi_ma


def tone_limits(
    luminance: np.ndarray, clip_percent: float, min_span: float,
) -> Optional[Tuple[float, float]]:
    """Choose the grey levels that map to black and white.

    Args:
        luminance (np.ndarray): uint8 luminance image.
        clip_percent (float): Percentage of pixels to clip in total.
        min_span (float): Smallest range to stretch, in grey levels.

    Returns:
        Optional[Tuple[float, float]]: (black, white) levels, or None
            when the frame has no tonal spread.
    """
    histogram = np.bincount(luminance.ravel(), minlength=GREY_LEVELS)
    cumulative = 100.0 * np.cumsum(histogram) / luminance.size

    brightness = float(np.searchsorted(cumulative, 50.0)) / MAX_GREY
    low = clip_percent * brightness
    high = 100.0 - clip_percent * (1.0 - brightness)
    # Opposite sides, so 0 and 100 give the darkest and brightest levels
    # present rather than running off the ends of the histogram.
    black = float(np.searchsorted(cumulative, low, side="right"))
    white = float(np.searchsorted(cumulative, high, side="left"))
    if white <= black:
        return None
    # Widen a narrow range around the median's own position, so capping
    # the stretch keeps dark frames dark and bright frames bright.
    missing = max(0.0, min_span - (white - black))
    return black - missing * brightness, white + missing * (1.0 - brightness)


def normalize_by_histogram(
    frame_bgr: np.ndarray, config: IlluminationConfig,
) -> Optional[np.ndarray]:
    """Stretch a frame between its histogram-chosen tone limits.

    The tone curve applies to luminance and reaches the colour channels
    as a per-pixel gain. Stretching the channels directly would subtract
    the same black level from each and turn a faint cast into a strong
    one, worst in the hazy frames that need the most stretching.

    Args:
        frame_bgr (np.ndarray): BGR uint8 frame.
        config (IlluminationConfig): Validated illumination config.

    Returns:
        Optional[np.ndarray]: Normalised uint8 frame, or None when the
            frame has no tonal spread.
    """
    luminance = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    limits = tone_limits(
        luminance, config.normalize_clip_percent, config.normalize_min_span,
    )
    if limits is None:
        return None
    levels = np.arange(GREY_LEVELS, dtype=np.float32)
    curve = MAX_GREY * require_csbdeep()(levels, *limits, clip=True)
    gain = (curve / np.maximum(levels, 1.0))[luminance]
    out = np.rint(frame_bgr * gain[:, :, None])
    return np.clip(out, 0, MAX_GREY).astype(np.uint8)
