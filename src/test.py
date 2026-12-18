import csv
from pathlib import Path
import time
import cv2

import config
from src.camera import Camera
from src.tracker import HandTracker

LOG_PATH = Path("logs/tune.csv")


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tracker = HandTracker(
        alpha=config.EMA_ALPHA,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        max_num_hands=config.MAX_NUM_HANDS,
    )

    dropped = 0
    frames = 0
    t0 = time.monotonic()
    last_obs = None
    min_pinch = float("inf")
    max_pinch = 0.0

    with LOG_PATH.open("w", newline="", encoding="utf-8") as f_csv:
        writer = csv.writer(f_csv)
        writer.writerow(["frame", "detected", "pinch_ratio", "palm_scale", "index_y", "alpha"])

        with Camera(
            index=config.CAMERA_INDEX,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            mirror=config.MIRROR_CAMERA,
        ) as cam:
            while True:
                frame = cam.read()
                if frame is None:
                    dropped += 1
                    if dropped >= config.MAX_DROPPED_FRAMES:
                        print("Too many dropped frames; exiting.")
                        break
                    continue

                dropped = 0
                frames += 1
                fps = frames / max(time.monotonic() - t0, 1e-6)

                obs = tracker.process(frame)
                last_obs = obs
                h, w = frame.shape[:2]

                if obs.detected and obs.landmarks is not None:
                    for x, y in obs.landmarks:
                        cv2.circle(frame, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)

                    if obs.pinch_ratio is not None:
                        min_pinch = min(min_pinch, obs.pinch_ratio)
                        max_pinch = max(max_pinch, obs.pinch_ratio)

                    pinch_txt = f"{obs.pinch_ratio:.3f}" if obs.pinch_ratio is not None else "n/a"
                    scale_txt = f"{obs.palm_scale:.3f}" if obs.palm_scale is not None else "n/a"
                    y_txt = f"{obs.index_tip[1]:.3f}" if obs.index_tip is not None else "n/a"

                    cv2.putText(
                        frame,
                        f"pinch={pinch_txt} (min={min_pinch if min_pinch < 1e9 else 0:.3f} max={max_pinch:.3f}) | scale={scale_txt} | y={y_txt}",
                        (16, 72),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 255, 0),
                        2,
                    )
                    writer.writerow([
                        frames,
                        1,
                        obs.pinch_ratio,
                        obs.palm_scale,
                        obs.index_tip[1] if obs.index_tip else "",
                        tracker.alpha,
                    ])
                else:
                    writer.writerow([frames, 0, "", "", "", tracker.alpha])

                cv2.putText(
                    frame,
                    f"{w}x{h} | FPS:{fps:.1f} | alpha:{tracker.alpha:.2f} | [/] tune  s:snap  r:reset  q:quit",
                    (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                )

                cv2.imshow(config.WINDOW_NAME, frame)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break
                if key == ord("["):
                    tracker.alpha = max(0.05, round(tracker.alpha - 0.05, 2))
                elif key == ord("]"):
                    tracker.alpha = min(0.95, round(tracker.alpha + 0.05, 2))
                elif key == ord("r"):
                    min_pinch = float("inf")
                    max_pinch = 0.0
                    tracker.reset()
                elif key == ord("s") and last_obs and last_obs.detected:
                    print(
                        f"SNAP alpha={tracker.alpha:.2f} "
                        f"pinch={last_obs.pinch_ratio} "
                        f"index_tip={last_obs.index_tip} "
                        f"min={min_pinch:.3f} max={max_pinch:.3f}"
                    )

    tracker.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()