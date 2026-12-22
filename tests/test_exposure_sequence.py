"""Exposure gating over frame sequences, through the real extractor loop.

Decoding is stubbed so each test controls every frame's brightness; the
estimator, gate, and ``config.yaml`` thresholds are the real ones. The
blur gate runs first and scores dark frames as blurred, so it is off
except where a test says otherwise. Fully offline.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from frame_extract import FrameExtractor, Settings
from frame_extract.models import VideoMetadata

CONFIG = Path(__file__).parent.parent / "config.yaml"
DAY = "CAR01_20240315_120000_CAM01.mp4"
NIGHT = "CAR01_20240316_020000_CAM01.mp4"
FPS = 30
HEIGHT, WIDTH = 240, 320


@pytest.fixture
def settings(tmp_path):
    base = Settings.load(CONFIG)
    return replace(
        base,
        input=replace(base.input, metadata_source="filename"),
        quality=replace(base.quality, blur_threshold=0.0),
        illumination=replace(
            base.illumination, forecast_provider="none",
            cache_path=str(tmp_path / "cache.json"),
        ),
    )


def _scene(index: int, scale: float = 1.0) -> np.ndarray:
    """A textured frame (mean grey ~120) that moves with ``index``."""
    rng = np.random.default_rng(index)
    y, x = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    gray = (
        120.0 + 50.0 * np.sin(0.2 * (x - 23.0 * index))
        + 20.0 * np.sin(0.3 * y) + rng.normal(0.0, 8.0, x.shape)
    )
    gray = np.clip(np.clip(gray, 0, 255) * scale, 0, 255).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _verdicts(settings, scales, output, video=DAY):
    """Run frames at one per second; return each one's verdict."""
    extractor = FrameExtractor(settings)
    verdicts = []
    evaluate = extractor.gate.evaluate

    def record(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        verdicts.append(result.reject_reason or "kept")
        return result

    frames = [
        (FPS * i, 1000.0 * i, _scene(i, s)) for i, s in enumerate(scales)
    ]
    metadata = VideoMetadata(FPS * len(frames), float(FPS), WIDTH, HEIGHT)
    with patch.object(extractor.gate, "evaluate", side_effect=record), \
            patch("frame_extract.extractor.read_metadata", return_value=metadata), \
            patch("frame_extract.extractor.VideoCapture"), \
            patch("frame_extract.extractor.TimestampedFrameIterator",
                  return_value=iter(frames)):
        kept, stats = extractor.extract(Path(video), output)
    assert len(kept) == verdicts.count("kept")
    for reason in ("blur", "underexposed", "overexposed", "duplicate"):
        assert stats[reason] == verdicts.count(reason)
    return verdicts


@pytest.mark.parametrize("probe", ["ground", "none"])
class TestSuddenJump:
    @pytest.mark.parametrize("scale", [0.05, 0.1, 0.3])
    def test_uniform_underexposure_rejected(self, settings, tmp_path, probe, scale):
        """One dark frame goes; the good frames after it stay."""
        settings = replace(
            settings, illumination=replace(settings.illumination, probe=probe),
        )
        got = _verdicts(settings, [1.0] * 5 + [scale] + [1.0] * 3, tmp_path)
        assert got == ["kept"] * 5 + ["underexposed"] + ["kept"] * 3

    @pytest.mark.parametrize("scale", [4.0, 12.0])
    def test_uniform_overexposure_rejected(self, settings, tmp_path, probe, scale):
        settings = replace(
            settings, illumination=replace(settings.illumination, probe=probe),
        )
        got = _verdicts(settings, [1.0] * 5 + [scale] + [1.0] * 3, tmp_path)
        assert got == ["kept"] * 5 + ["overexposed"] + ["kept"] * 3


class TestDefaultGates:
    def test_overexposure_rejected_with_blur_gate_on(self, settings, tmp_path):
        """Overexposed frames are sharp, so only exposure can stop them."""
        blur = Settings.load(CONFIG).quality.blur_threshold
        settings = replace(
            settings, quality=replace(settings.quality, blur_threshold=blur),
        )
        got = _verdicts(settings, [1.0] * 5 + [4.0, 1.0], tmp_path)
        assert got == ["kept"] * 5 + ["overexposed", "kept"]


class TestGenuineLightChange:
    @pytest.mark.parametrize("stops_per_frame", [0.2, 0.35])
    def test_gradual_change_kept(self, settings, tmp_path, stops_per_frame):
        """Dims by 1.75 stops, more than the tolerance, and recovers."""
        steps = round(1.75 / stops_per_frame)
        down = [2.0 ** (-stops_per_frame * i) for i in range(steps + 1)]
        got = _verdicts(settings, down + down[::-1], tmp_path)
        assert set(got) == {"kept"}

    def test_mild_brief_tunnel_kept(self, settings, tmp_path):
        got = _verdicts(settings, [1.0] * 4 + [0.5] * 3 + [1.0] * 4, tmp_path)
        assert set(got) == {"kept"}

    def test_deep_brief_tunnel_costs_only_its_edges(self, settings, tmp_path):
        """Entry looks like an exposure error; persistence settles it."""
        got = _verdicts(settings, [1.0] * 4 + [0.27] * 5 + [1.0] * 4, tmp_path)
        assert got == (
            ["kept"] * 4 + ["underexposed"] + ["kept"] * 4
            + ["overexposed"] + ["kept"] * 3
        )

    def test_unusable_stretch_does_not_move_the_baseline(self, settings, tmp_path):
        """However long a blackout lasts, the first good frame is kept."""
        got = _verdicts(settings, [1.0] * 4 + [0.05] * 8 + [1.0] * 3, tmp_path)
        assert got == ["kept"] * 4 + ["underexposed"] * 8 + ["kept"] * 3


class TestFirstFrame:
    @pytest.mark.parametrize("scale, reason", [
        (0.05, "underexposed"), (0.1, "underexposed"),
        (4.0, "overexposed"), (12.0, "overexposed"),
    ])
    def test_bad_first_frame_rejected(self, settings, tmp_path, scale, reason):
        """It is dropped and does not become the baseline."""
        got = _verdicts(settings, [scale] + [1.0] * 4, tmp_path)
        assert got == [reason] + ["kept"] * 4

    def test_several_bad_first_frames_rejected(self, settings, tmp_path):
        got = _verdicts(settings, [0.05] * 3 + [1.0] * 3, tmp_path)
        assert got == ["underexposed"] * 3 + ["kept"] * 3


class TestNight:
    def test_dark_night_footage_kept(self, settings, tmp_path):
        """Mean grey ~12: under the daylight floor, normal after dark."""
        assert set(_verdicts(settings, [0.1] * 5, tmp_path, NIGHT)) == {"kept"}
        assert set(_verdicts(settings, [0.1] * 5, tmp_path, DAY)) == {
            "underexposed"
        }

    def test_black_first_frame_rejected(self, settings, tmp_path):
        got = _verdicts(settings, [0.0] + [0.1] * 3, tmp_path, NIGHT)
        assert got == ["underexposed"] + ["kept"] * 3


class TestStepLimit:
    @pytest.mark.parametrize("step", [0.0, 1.5, 2.0])
    def test_step_must_stay_below_tolerance(self, settings, step):
        with pytest.raises(ValueError):
            replace(settings.illumination, max_gain_step_stops=step)
