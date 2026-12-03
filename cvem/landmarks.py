"""MediaPipe Face Landmarker wrapper — the shared vision engine.

Produces 478 3D landmarks per frame and derives:
  * a face bounding box (pixel coords), and
  * a forehead ROI box (pixel coords) that the rPPG module (Slice 3) samples.

The model file is auto-downloaded on first use. VIDEO running mode is stateful
and must be driven from a single thread with strictly-increasing timestamps —
which is exactly how `cvem.analysis.VideoAnalyzer` calls it, from its one
analysis thread, keyed off the capture thread's monotonic frame index.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np
import mediapipe as mp

from cvem.core.config import get_config

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
_MODEL_PATH = os.path.join(_MODEL_DIR, "face_landmarker.task")


def ensure_model() -> str:
    """Download the face_landmarker task model once; return its local path."""
    os.makedirs(_MODEL_DIR, exist_ok=True)
    if not os.path.exists(_MODEL_PATH):
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    return _MODEL_PATH


@dataclass
class FaceResult:
    landmarks: np.ndarray | None              # (478, 3) normalized x,y,z; None if no face
    bbox: tuple[int, int, int, int] | None    # face box (x1, y1, x2, y2) in pixels
    roi_bbox: tuple[int, int, int, int] | None  # forehead ROI (x1, y1, x2, y2) in pixels

    @property
    def detected(self) -> bool:
        return self.landmarks is not None


class FaceLandmarker:
    def __init__(self, cfg=None) -> None:
        cfg = cfg or get_config()
        self._roi_x = cfg.roi.x
        self._roi_y = cfg.roi.y
        base = mp.tasks.BaseOptions(model_asset_path=ensure_model())
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,                 # available for a lightweight emotion path
            output_facial_transformation_matrixes=True,   # head pose, for later use
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FaceResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            return FaceResult(landmarks=None, bbox=None, roi_bbox=None)

        pts = np.array([[lm.x, lm.y, lm.z] for lm in result.face_landmarks[0]], dtype=np.float32)

        xs = np.clip(pts[:, 0] * w, 0, w - 1)
        ys = np.clip(pts[:, 1] * h, 0, h - 1)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        bw, bh = x2 - x1, y2 - y1

        roi = (
            int(x1 + self._roi_x[0] * bw), int(y1 + self._roi_y[0] * bh),
            int(x1 + self._roi_x[1] * bw), int(y1 + self._roi_y[1] * bh),
        )
        return FaceResult(landmarks=pts, bbox=(x1, y1, x2, y2), roi_bbox=roi)


def draw(frame_bgr: np.ndarray, result: FaceResult) -> np.ndarray:
    """Overlay landmarks, face box, and the rPPG ROI onto the frame (in place)."""
    if not result.detected:
        cv2.putText(frame_bgr, "no face", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    for x, y in result.landmarks[:, :2]:
        cv2.circle(frame_bgr, (int(x * w), int(y * h)), 1, (0, 200, 0), -1)

    if result.bbox:
        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (255, 255, 0), 1)
    if result.roi_bbox:
        rx1, ry1, rx2, ry2 = result.roi_bbox
        cv2.rectangle(frame_bgr, (rx1, ry1), (rx2, ry2), (0, 255, 255), 2)
        cv2.putText(frame_bgr, "rPPG ROI", (rx1, ry1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return frame_bgr
