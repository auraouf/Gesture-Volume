from dataclasses import dataclass
import math
import cv2
import mediapipe as mp
import numpy as np

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_MCP = 9


@dataclass
class HandObservation:
    detected: bool
    handedness: str | None = None
    landmarks: np.ndarray | None = None  # shape (21, 2) smoothed normalized (x, y)
    pinch_ratio: float | None = None
    index_tip: tuple[float, float] | None = None
    palm_scale: float | None = None


class HandTracker:
    def __init__(
        self,
        alpha: float = 0.35,
        min_detection_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
        max_num_hands: int = 1,
    ) -> None:
        self.alpha = float(alpha)
        self._smoothed: np.ndarray | None = None
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_num_hands,
            model_complexity=1,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def process(self, bgr_frame: np.ndarray) -> HandObservation:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        result = self._hands.process(rgb)

        if not result.multi_hand_landmarks:
            self._smoothed = None
            return HandObservation(detected=False)

        hand_lms = result.multi_hand_landmarks[0]
        label = (
            result.multi_handedness[0].classification[0].label
            if result.multi_handedness
            else None
        )

        raw = np.array([[lm.x, lm.y] for lm in hand_lms.landmark], dtype=np.float32)

        if self._smoothed is None:
            smoothed = raw
        else:
            smoothed = self.alpha * raw + (1.0 - self.alpha) * self._smoothed
        self._smoothed = smoothed

        palm_scale = self._dist(smoothed[WRIST], smoothed[MIDDLE_MCP])
        if palm_scale < 1e-5:
            pinch_ratio = None
        else:
            pinch_ratio = self._dist(smoothed[THUMB_TIP], smoothed[INDEX_TIP]) / palm_scale

        index_xy = (float(smoothed[INDEX_TIP, 0]), float(smoothed[INDEX_TIP, 1]))
        if math.isnan(index_xy[0]) or math.isnan(index_xy[1]):
            return HandObservation(detected=False)

        return HandObservation(
            detected=True,
            handedness=label,
            landmarks=smoothed.copy(),
            pinch_ratio=pinch_ratio,
            index_tip=index_xy,
            palm_scale=palm_scale,
        )

    def close(self) -> None:
        self._hands.close()