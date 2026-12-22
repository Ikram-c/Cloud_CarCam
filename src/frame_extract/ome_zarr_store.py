"""OME-Zarr export: one JPEG XL compressed store per video.

Layout of ``<video-stem>.ome.zarr`` (OME-Zarr 0.5, Zarr v3)::

    0              (t, c, y, x) uint8 RGB, one chunk per kept frame
    frame_index    (t,) source-frame index of each kept frame
    timestamps_ms  (t,) presentation time of each kept frame

A chunk holds exactly one frame encoded as a standalone JPEG XL image,
because an image codec shrinks camera frames far better than the usual
byte-oriented Zarr codecs (Blosc, Zstd) do, and frames sampled a second
apart share too little to gain from being compressed together. No
downsampled pyramid levels are written, as they would only add bytes.
"""

import logging
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import zarr
from imagecodecs.zarr import Jpegxl
from ome_zarr.format import CurrentFormat
from ome_zarr.writer import write_multiscales_metadata
from zarr.codecs import TransposeCodec

from .models import ExtractedFrame

logger = logging.getLogger(__name__)

STORE_SUFFIX = ".ome.zarr"
IMAGE_PATH = "0"
AXES = ("t", "c", "y", "x")
CHANNEL_COLORS = {"red": "FF0000", "green": "00FF00", "blue": "0000FF"}

# JPEG XL expects interleaved pixels, OME-Zarr mandates channels first.
TCYX_TO_TYXC = (0, 2, 3, 1)
ALL_CORES = 0


class OmeZarrFrameStore:
    """Streams kept frames of one video into an OME-Zarr image.

    Frames are written as they arrive, so memory use does not grow with
    video length. OME metadata is written last, by ``finalize``: a store
    without it belongs to an extraction that did not complete.
    """

    def __init__(self, path: Path, distance: float, effort: int):
        """Configure the store; nothing is written until ``append``.

        Args:
            path (Path): Store directory; replaced if it exists.
            distance (float): JPEG XL distance, 0 for lossless.
            effort (int): JPEG XL effort, higher is smaller and slower.
        """
        self.path = path
        self._codec = Jpegxl(
            distance=distance, effort=effort, numthreads=ALL_CORES,
        )
        self._format = CurrentFormat()
        self._group: Optional[zarr.Group] = None
        self._image: Optional[zarr.Array] = None

    def append(self, frame: np.ndarray) -> Path:
        """Compress one frame onto the end of the time axis.

        Args:
            frame (np.ndarray): BGR uint8 frame, as read by OpenCV.

        Returns:
            Path: The chunk file holding the frame, itself a valid
                JPEG XL image.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        channels_first = np.moveaxis(rgb, -1, 0)
        if self._image is None:
            self._create(channels_first.shape)
        index = self._image.shape[0]
        self._image.append(channels_first[np.newaxis])
        chunk_key = self._image.metadata.encode_chunk_key((index, 0, 0, 0))
        return self.path / IMAGE_PATH / chunk_key

    def finalize(self, frames: List[ExtractedFrame], fps: float, every: int):
        """Write per-frame arrays, provenance, and the OME metadata.

        Gates drop frames, so the time axis is irregular: its OME scale
        is the nominal sampling period, while ``timestamps_ms`` holds
        the exact times.

        Args:
            frames (List[ExtractedFrame]): Records of the appended
                frames, in order. A no-op when empty.
            fps (float): Source video frame rate.
            every (int): Sampling stride in source frames.
        """
        if not frames:
            return
        self._group.create_array(
            "frame_index", data=np.array([f.frame_index for f in frames]),
        )
        self._group.create_array(
            "timestamps_ms",
            data=np.array([f.timestamp_sec * 1000.0 for f in frames]),
        )
        self._group.attrs.update({
            "source_video": frames[0].video_path.name,
            "fps": fps,
            "every": every,
        })
        write_multiscales_metadata(
            self._group,
            datasets=[{
                "path": IMAGE_PATH,
                "coordinateTransformations": [
                    {"type": "scale", "scale": [every / fps, 1.0, 1.0, 1.0]},
                ],
            }],
            fmt=self._format,
            axes=list(AXES),
            axes_units={"t": "second"},
            name=self.path.name.removesuffix(STORE_SUFFIX),
            metadata={"omero": {"channels": _rgb_channels()}},
        )
        logger.info("OME-Zarr: %s (%d frames)", self.path, len(frames))

    def _create(self, frame_shape: tuple):
        """Create the group and an empty, growable image array.

        Args:
            frame_shape (tuple): (c, y, x) shape shared by all frames.
        """
        self._group = zarr.open_group(
            self.path, mode="w", zarr_format=self._format.zarr_format,
        )
        self._image = self._group.create_array(
            IMAGE_PATH,
            shape=(0, *frame_shape),
            chunks=(1, *frame_shape),
            dtype=np.uint8,
            filters=TransposeCodec(order=TCYX_TO_TYXC),
            serializer=self._codec,
            compressors=None,  # JPEG XL output is already entropy coded
            dimension_names=AXES,
        )


def _rgb_channels() -> list:
    """Describe the channels so that viewers render true colour."""
    window = {"min": 0, "max": 255, "start": 0, "end": 255}
    return [
        {"label": label, "color": color, "window": window, "active": True}
        for label, color in CHANNEL_COLORS.items()
    ]
