"""Fusion of the sky-model prior with per-frame probe measurements.

A complementary filter on the log-gain state g (observed minus
expected log intensity): probe deltas propagate g between frames
(relative, low-noise), and the full-frame observed mean pulls g
toward an absolute value (noisy, scene-dependent) with weight
``fusion_gain``. Forecast changes enter through the prior itself.

The exposure band is centred not on g but on a baseline that follows
g by at most ``max_gain_step_stops`` per frame, and each frame is
judged against the band predicted *before* that frame is folded in.
A band centred on g itself moves with the frame it should judge: a
uniform exposure jump shows up in full in the probe delta.
"""

import logging
import math
from datetime import datetime
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import IlluminationConfig
from .gnss import GnssTrack
from .models import IlluminationPrior, IlluminationState
from .normalization import normalize_by_histogram, require_csbdeep
from .probes import GroundProbe, VehicleProbe
from .sky_model import SkyModel

logger = logging.getLogger(__name__)

LOG_UNITS_PER_STOP = float(np.log(2.0))


class IlluminationEstimator:
    """Per-frame illumination state from prior plus probes."""

    def __init__(
        self,
        config: IlluminationConfig,
        track_nodes: Optional[List[dict]] = None,
        mean_limits: Tuple[float, float] = (-math.inf, math.inf),
    ):
        """Wire the sky model, telemetry track, and configured probes.

        Args:
            config (IlluminationConfig): Validated illumination config.
            track_nodes (Optional[List[dict]]): Shared GPX telemetry
                nodes; None selects the fixed-location fallback.
            mean_limits (Tuple[float, float]): Absolute (min, max)
                mean grey level of a usable frame. Frames outside it
                never set or move the exposure baseline.

        Raises:
            ImportError: If ``normalize_output`` is set without csbdeep.
        """
        if config.normalize_output:
            require_csbdeep()
        self.config = config
        self._mean_limits = mean_limits
        self.sky = SkyModel(config)
        self.track = GnssTrack(config, track_nodes)
        self.ground = GroundProbe(config) if config.probe in ("ground", "both") else None
        self.vehicle = (
            VehicleProbe(config) if config.probe in ("vehicle", "both") else None
        )
        self._gain: float = 0.0
        self._baseline: float = 0.0
        self._initialised = False

    def reset(self):
        """Clear state between videos."""
        self._gain = 0.0
        self._baseline = 0.0
        self._initialised = False
        if self.ground is not None:
            self.ground.reset()
        if self.vehicle is not None:
            self.vehicle.reset()

    def update(
        self, dt: datetime, frame_bgr: np.ndarray
    ) -> Optional[Tuple[IlluminationPrior, IlluminationState]]:
        """Fuse the prior with probe measurements for one frame.

        Args:
            dt (datetime): Timezone-aware frame timestamp.
            frame_bgr (np.ndarray): BGR frame (post-crop).

        Returns:
            Optional[Tuple]: (prior, state), or None when position is
                unavailable for this timestamp. ``state`` carries the
                bounds to judge this frame by, fixed before the frame
                itself was folded in.

        Raises:
            ValueError: If the frame is empty.
        """
        if frame_bgr.size == 0:
            raise ValueError("frame must be non-empty")
        fix = self.track.position(dt)
        if fix is None:
            logger.debug("No GNSS fix for %s; illumination skipped", dt)
            return None
        prior = self.sky.prior(dt, fix.lat, fix.lon)
        band = self.exposure_band(prior)
        low, high = self.mean_limits(prior)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        observed = float(np.mean(np.log(gray.astype(np.float32) + 1.0)))
        absolute = observed - prior.expected_log_intensity
        usable = low <= float(np.mean(gray)) <= high

        deltas, sources = [], []
        if self.ground is not None:
            d = self.ground.measure(frame_bgr)
            if d is not None:
                deltas.append(d)
                sources.append("ground_probe")
        if self.vehicle is not None:
            d = self.vehicle.measure(frame_bgr)
            if d is not None:
                deltas.append(d)
                sources.append("vehicle_probe")

        if not self._initialised:
            # Re-seed until a usable frame arrives; a delta measured
            # against an unusable frame says nothing about the scene.
            deltas, sources = [], []
            self._gain = self._baseline = absolute
            self._initialised = usable
            source = "prior"
        else:
            propagated = self._gain + (float(np.mean(deltas)) if deltas else 0.0)
            k = self.config.fusion_gain
            self._gain = (1.0 - k) * propagated + k * absolute
            source = "fused" if deltas else "prior"
            if usable:
                step = self.config.max_gain_step_stops * LOG_UNITS_PER_STOP
                self._baseline += float(
                    np.clip(self._gain - self._baseline, -step, step)
                )
        confidence = min(
            1.0,
            self.config.confidence_base
            + self.config.confidence_per_probe * len(deltas),
        )
        state = IlluminationState(
            log_gain=self._gain,
            observed_log_mean=observed,
            expected_log_intensity=prior.expected_log_intensity,
            confidence=confidence,
            source=sources[0] if len(sources) == 1 else source,
            exposure_band=band,
            mean_limits=(low, high),
        )
        return prior, state

    def exposure_band(
        self, prior: IlluminationPrior
    ) -> Optional[Tuple[float, float]]:
        """Predict the acceptable band for the *next* frame.

        Call it before ``update`` folds that frame in; ``update`` does
        so itself and reports the result as ``state.exposure_band``.

        Args:
            prior (IlluminationPrior): The next frame's prior.

        Returns:
            Optional[Tuple[float, float]]: (low, high) observed mean
                log grey, the baseline plus or minus the tolerance in
                photographic stops; None until a usable frame has set
                the baseline.
        """
        if not self._initialised:
            return None
        center = prior.expected_log_intensity + self._baseline
        half = self.config.exposure_tolerance_stops * LOG_UNITS_PER_STOP
        return center - half, center + half

    def mean_limits(self, prior: IlluminationPrior) -> Tuple[float, float]:
        """Absolute mean-grey limits that apply at the prior's time.

        Genuine night footage sits below any useful daylight floor, so
        after dark the floor drops to the bottom of the band around the
        sky model's own expectation.

        Args:
            prior (IlluminationPrior): The frame's prior.

        Returns:
            Tuple[float, float]: (min, max) linear mean grey level.
        """
        low, high = self._mean_limits
        if not prior.daylight:
            half = self.config.exposure_tolerance_stops * LOG_UNITS_PER_STOP
            low = min(low, math.exp(prior.expected_log_intensity - half) - 1.0)
        return low, high

    def normalize(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Normalise a frame's tones from its own luminance histogram.

        A frame with no tonal spread has no histogram to work from, so
        the current gain estimate is divided out instead.

        Args:
            frame_bgr (np.ndarray): BGR frame, already accepted by the
                exposure gate: normalising first would hide the
                brightness error the gate looks for.

        Returns:
            np.ndarray: Normalised uint8 frame.
        """
        normalized = normalize_by_histogram(frame_bgr, self.config)
        if normalized is not None:
            return normalized
        scale = float(np.exp(-self._gain))
        out = frame_bgr.astype(np.float32) * scale
        return np.clip(out, 0, 255).astype(np.uint8)
