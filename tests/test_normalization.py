"""Histogram-driven tone normalisation tests. Fully offline."""

import builtins
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from frame_extract import FrameExtractor, Settings
from frame_extract.illumination import IlluminationEstimator
from frame_extract.models import VideoMetadata
from frame_extract.normalization import normalize_by_histogram, tone_limits

CONFIG = Path(__file__).parent.parent / "config.yaml"


@pytest.fixture
def config(tmp_path):
    return replace(
        Settings.load(CONFIG).illumination, forecast_provider="none",
        cache_path=str(tmp_path / "cache.json"),
    )


def _with_outliers(low: int, high: int, outlier: int) -> np.ndarray:
    """A 100x100 grey ramp with 2% of pixels at one outlying level."""
    gray = np.linspace(low, high, 10_000).round().astype(np.uint8)
    gray[::50] = outlier
    return gray.reshape(100, 100)


def _bgr(gray: np.ndarray) -> np.ndarray:
    return np.repeat(gray[:, :, None], 3, axis=2)


def _textured() -> np.ndarray:
    return _bgr(
        np.random.default_rng(0).integers(40, 120, (240, 320), dtype=np.uint8)
    )


def _extractor(config, tmp_path) -> FrameExtractor:
    base = Settings.load(CONFIG)
    return FrameExtractor(replace(
        base,
        input=replace(base.input, metadata_source="filename"),
        illumination=replace(config, normalize_output=True),
    ))


class TestToneLimits:
    def test_dark_frame_ignores_headlights(self):
        """2% of white pixels must not hold a dark scene down."""
        black, white = tone_limits(_with_outliers(5, 80, 255), 3.0, 48.0)
        assert black == pytest.approx(5, abs=2)
        assert white == pytest.approx(80, abs=3)

    def test_bright_frame_ignores_deep_shadows(self):
        black, white = tone_limits(_with_outliers(170, 250, 0), 3.0, 48.0)
        assert black == pytest.approx(170, abs=3)
        assert white == pytest.approx(250, abs=2)

    def test_zero_clip_spans_the_levels_present(self):
        gray = np.linspace(60, 200, 10_000).round().astype(np.uint8)
        assert tone_limits(gray, 0.0, 48.0) == (60.0, 200.0)

    def test_narrow_range_is_widened_to_the_minimum(self):
        gray = np.linspace(5, 15, 10_000).round().astype(np.uint8)
        black, white = tone_limits(gray, 3.0, 48.0)
        assert white - black == pytest.approx(48.0)

    def test_flat_frame_has_no_limits(self):
        assert tone_limits(np.full((10, 10), 100, np.uint8), 3.0, 48.0) is None


class TestNormalizeByHistogram:
    @pytest.fixture(autouse=True)
    def _csbdeep(self):
        pytest.importorskip("csbdeep")

    def test_dark_frame_brightened(self, config):
        frame = _bgr(_with_outliers(5, 80, 255))
        out = normalize_by_histogram(frame, config)
        assert out.dtype == np.uint8 and out.shape == frame.shape
        assert np.median(out) > 2.5 * np.median(frame)

    def test_well_exposed_frame_barely_changes(self, config):
        frame = _bgr(np.linspace(0, 255, 10_000).astype(np.uint8).reshape(100, 100))
        out = normalize_by_histogram(frame, config)
        assert np.abs(out.astype(int) - frame.astype(int)).max() <= 5

    @pytest.mark.parametrize("low, high, median_range", [
        (5, 15, (0, 127)), (200, 210, (128, 255)),
    ])
    def test_low_contrast_frame_keeps_its_character(
        self, config, low, high, median_range,
    ):
        """The stretch cap leaves a frame on its own side of mid-grey."""
        frame = _bgr(
            np.linspace(low, high, 10_000).astype(np.uint8).reshape(100, 100)
        )
        median = np.median(normalize_by_histogram(frame, config))
        assert median_range[0] <= median <= median_range[1]

    @pytest.mark.parametrize("low, high", [(5, 80), (160, 220)])
    def test_colour_cast_not_amplified(self, config, low, high):
        """Channel ratios survive, so grey stays grey and haze not blue."""
        gray = np.linspace(low, high, 10_000).reshape(100, 100)
        frame = np.stack([gray * 1.05, gray, gray * 0.95], axis=2)
        out = normalize_by_histogram(np.rint(frame).astype(np.uint8), config)
        blue, _, red = np.moveaxis(out.astype(float), 2, 0)
        visible = (red > 40) & (blue < 255)
        assert visible.any()
        assert (blue / red)[visible] == pytest.approx(1.05 / 0.95, abs=0.1)

    def test_accepted_frames_are_judged_raw_and_saved_normalised(
        self, config, tmp_path,
    ):
        """The gate must see the brightness that normalising removes."""
        extractor = _extractor(config, tmp_path)
        frame = _textured()
        seen, saved = [], []
        evaluate = extractor.gate.evaluate

        def record(judged, **kwargs):
            seen.append(judged.copy())
            return evaluate(judged, **kwargs)

        def write(out, *_):
            saved.append(out.copy())
            return tmp_path / "frame.png"

        with patch.object(extractor.gate, "evaluate", side_effect=record), \
                patch.object(extractor, "_write_frame", side_effect=write), \
                patch("frame_extract.extractor.read_metadata",
                      return_value=VideoMetadata(30, 30.0, 320, 240)), \
                patch("frame_extract.extractor.VideoCapture"), \
                patch("frame_extract.extractor.TimestampedFrameIterator",
                      return_value=iter([(0, 0.0, frame)])):
            kept, _ = extractor.extract(
                Path("CAR01_20240315_120000_CAM01.mp4"), tmp_path,
            )
        assert kept[0].normalized
        assert np.array_equal(seen[0], frame)
        assert np.array_equal(
            saved[0], normalize_by_histogram(frame, extractor.illumination.config),
        )


class TestOptionalDependency:
    def test_missing_csbdeep_fails_at_construction(self, config):
        """Not on the first accepted frame, halfway into a run."""
        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name.startswith("csbdeep"):
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=blocked):
            IlluminationEstimator(config)
            with pytest.raises(ImportError, match="normalize"):
                IlluminationEstimator(replace(config, normalize_output=True))
