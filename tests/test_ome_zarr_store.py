"""Offline tests for the JPEG XL compressed OME-Zarr frame store."""

from pathlib import Path

import cv2
import imagecodecs
import numpy as np
import pytest
import zarr
from ome_zarr.classes import OMEZarrMultiscale
from ome_zarr_models.v05.image import Image

from frame_extract.models import ExtractedFrame
from frame_extract.ome_zarr_store import OmeZarrFrameStore

FPS = 30.0
EVERY = 15
FAST_EFFORT = 1


def _camera_like_frames(count: int = 3) -> list:
    """Smooth, lightly noisy BGR frames whose channels all differ."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:120, 0:160].astype(np.float32)
    base = np.stack([x, 40 + y, 200 - x], axis=-1)
    return [
        np.clip(base + 5 * i + rng.normal(0, 2, base.shape), 0, 255).astype(np.uint8)
        for i in range(count)
    ]


def _write_store(path: Path, frames: list, distance: float = 0.0) -> list:
    """Write frames to a finalized store and return their records."""
    store = OmeZarrFrameStore(path, distance=distance, effort=FAST_EFFORT)
    records = [
        ExtractedFrame(Path("clip.mp4"), i * EVERY, i * EVERY / FPS,
                       store.append(frame), 100.0, 120.0)
        for i, frame in enumerate(frames)
    ]
    store.finalize(records, fps=FPS, every=EVERY)
    return records


@pytest.fixture
def store_path(tmp_path):
    return tmp_path / "clip.ome.zarr"


def test_round_trip_is_lossless_rgb(store_path):
    """ome-zarr's own reader must return the exact pixels, as RGB."""
    frames = _camera_like_frames()
    _write_store(store_path, frames)
    image = OMEZarrMultiscale.from_ome_zarr(str(store_path)).images[0]
    expected = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    actual = np.moveaxis(image.data.compute(), 1, -1)
    np.testing.assert_array_equal(actual, expected)


def test_metadata_is_valid_ome_zarr(store_path):
    _write_store(store_path, _camera_like_frames())
    group = zarr.open_group(store_path, mode="r")
    Image.from_zarr(group)  # raises if the metadata violates the spec
    ome = group.attrs["ome"]
    assert ome["version"] == "0.5"
    assert [a["name"] for a in ome["multiscales"][0]["axes"]] == ["t", "c", "y", "x"]
    transform, = ome["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert transform["scale"] == [EVERY / FPS, 1.0, 1.0, 1.0]


def test_per_frame_arrays_follow_records(store_path):
    records = _write_store(store_path, _camera_like_frames())
    group = zarr.open_group(store_path, mode="r")
    assert list(group["frame_index"][:]) == [r.frame_index for r in records]
    assert list(group["timestamps_ms"][:]) == [0.0, 500.0, 1000.0]
    assert group.attrs["source_video"] == "clip.mp4"


def test_output_path_is_standalone_jpegxl(store_path):
    """The manifest path must lead to that frame alone, without Zarr."""
    frames = _camera_like_frames()
    records = _write_store(store_path, frames)
    decoded = imagecodecs.jpegxl_decode(records[1].output_path.read_bytes())
    np.testing.assert_array_equal(
        decoded, cv2.cvtColor(frames[1], cv2.COLOR_BGR2RGB),
    )


def test_distance_trades_fidelity_for_size(store_path, tmp_path):
    frame = _camera_like_frames(1)
    lossless, = _write_store(store_path, frame)
    lossy, = _write_store(tmp_path / "lossy.ome.zarr", frame, distance=1.0)
    assert lossy.output_path.stat().st_size < lossless.output_path.stat().st_size


def test_rewrite_replaces_previous_store(store_path):
    _write_store(store_path, _camera_like_frames(3))
    _write_store(store_path, _camera_like_frames(1))
    assert zarr.open_group(store_path, mode="r")["0"].shape[0] == 1


def test_no_frames_writes_nothing(store_path):
    _write_store(store_path, [])
    assert not store_path.exists()
