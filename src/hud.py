import cv2
import numpy as np

from src.gestures import GestureOutput, GestureState
from src.tracker import HandObservation, INDEX_TIP, THUMB_TIP

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def _state_color(state: GestureState) -> tuple[int, int, int]:
    if state == GestureState.SCRUBBING:
        return (0, 255, 180)
    if state == GestureState.ARMING:
        return (0, 215, 255)
    return (180, 180, 180)


def draw_hud(
    frame: np.ndarray,
    obs: HandObservation,
    gesture: GestureOutput,
    *,
    fps: float,
    alpha: float,
    volume: float | None = None,
    dry_run: bool = True,
    lost_frames: int = 0,
) -> np.ndarray:
    h, w = frame.shape[:2]
    state_color = _state_color(gesture.state)

    if obs.detected and obs.landmarks is not None:
        pts = [
            (int(np.clip(x, 0.0, 1.0) * w), int(np.clip(y, 0.0, 1.0) * h))
            for x, y in obs.landmarks
        ]

        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (90, 140, 90), 1)
        for px, py in pts:
            cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)

        # Pinch chord between thumb and index tips
        thumb_pt, index_pt = pts[THUMB_TIP], pts[INDEX_TIP]
        cv2.line(frame, thumb_pt, index_pt, state_color, 2)
        cv2.circle(frame, index_pt, 7, state_color, -1)

        if gesture.state == GestureState.SCRUBBING and gesture.anchor_y is not None:
            anchor_y_px = int(np.clip(gesture.anchor_y, 0.0, 1.0) * h)
            cv2.line(frame, (0, anchor_y_px), (w, anchor_y_px), (0, 255, 255), 1)
            cv2.line(frame, (index_pt[0], anchor_y_px), index_pt, (0, 255, 255), 2)

    # Top status bar
    mode = "DRY_RUN" if dry_run else "LIVE"
    cv2.rectangle(frame, (0, 0), (w, 68), (20, 20, 20), -1)
    cv2.putText(
        frame,
        f"{mode} | {gesture.state.value} | FPS:{fps:.1f} | alpha:{alpha:.2f} | lost:{lost_frames}",
        (14, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        state_color,
        2,
    )

    pinch_str = f"{obs.pinch_ratio:.3f}" if (obs.detected and obs.pinch_ratio is not None) else "---"
    vol_str = f"{int(round(volume * 100))}%" if volume is not None else "---"
    cv2.putText(
        frame,
        f"pinch:{pinch_str} | vol:{vol_str} | Q:quit",
        (14, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (230, 230, 230),
        1,
    )

    # Right-edge volume meter
    if volume is not None:
        v = float(np.clip(volume, 0.0, 1.0))
        bar_x0, bar_x1 = w - 34, w - 14
        bar_y0, bar_y1 = 92, h - 28
        cv2.rectangle(frame, (bar_x0, bar_y0), (bar_x1, bar_y1), (80, 80, 80), 2)
        fill_y = int(bar_y1 - v * (bar_y1 - bar_y0))
        cv2.rectangle(frame, (bar_x0 + 2, fill_y), (bar_x1 - 2, bar_y1 - 2), state_color, -1)

    return frame