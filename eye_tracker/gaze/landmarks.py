"""Face landmark detection via MediaPipe FaceLandmarker (Tasks API).

Landmark indices (478-point mesh, iris refined):
  left iris:  468-472   right iris:  473-477
  left eye corners: 33 (outer), 133 (inner)
  right eye corners: 263 (outer), 362 (inner)
  left eye lids: 159 (top), 145 (bottom)
  right eye lids: 386 (top), 374 (bottom)
"""

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

MODEL_PATH = "models/face_landmarker.task"

LEFT_IRIS = range(468, 473)
RIGHT_IRIS = range(473, 478)
LEFT_EYE = {"outer": 33, "inner": 133, "top": 159, "bottom": 145}
RIGHT_EYE = {"outer": 263, "inner": 362, "top": 386, "bottom": 374}


class Landmarker:
    def __init__(self, model_path: str = MODEL_PATH):
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr, timestamp_ms: int):
        """Return list of 478 landmarks (each has .x/.y normalized 0-1), or None if no face."""
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_bgr[:, :, ::-1])
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        faces = result.face_landmarks
        return faces[0] if faces else None
