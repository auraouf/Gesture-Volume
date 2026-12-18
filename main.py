import signal
import time
import cv2

import config
from src.camera import Camera
from src.gestures import GestureEngine
from src.hud import draw_hud
from src.tracker import HandTracker

try:
    from src.actions import AudioController
except ImportError:
    AudioController = None  # type: ignore[assignment]

_RUNNING = True


def _handle_sigint(signum, frame) -> None:
    global _RUNNING
    _RUNNING = False


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def main() -> None:
    signal.signal(signal.SIGINT, _handle_sigint)

    show_hud = getattr(config, "SHOW_HUD", True)
    volume_step_sec = getattr(config, "VOLUME_APPLY_INTERVAL_SEC", 0.04)
    volume_gain = getattr(config, "VOLUME_GAIN", 0.35)

    tracker = HandTracker(
        alpha=config.EMA_ALPHA,
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        max_num_hands=config.MAX_NUM_HANDS,
    )

    engine = GestureEngine(
        pinch_enter_ratio=config.PINCH_ENTER_RATIO,
        pinch_exit_ratio=config.PINCH_EXIT_RATIO,
        pinch_arm_frames=config.PINCH_ARM_FRAMES,
        slide_deadzone=config.SLIDE_DEADZONE,
        slide_range_y=config.SLIDE_RANGE_Y,
        lost_hand_grace_frames=config.LOST_HAND_GRACE_FRAMES,
    )

    audio = None
    current_volume = 0.5
    if AudioController is not None:
        audio = AudioController(dry_run=config.DRY_RUN)
        fetched = audio.get_volume() if hasattr(audio, "get_volume") else None
        if fetched is not None:
            current_volume = _clamp01(float(fetched))

    dropped = 0
    lost_frames = 0
    frames = 0
    last_apply_time = 0.0
    t_start = time.monotonic()

    try:
        with Camera(
            index=config.CAMERA_INDEX,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            mirror=config.MIRROR_CAMERA,
        ) as cam:
            while _RUNNING:
                frame = cam.read()
                if frame is None:
                    dropped += 1
                    if dropped >= config.MAX_DROPPED_FRAMES:
                        print("Camera stream lost; exiting.")
                        break
                    continue

                dropped = 0
                frames += 1
                now = time.monotonic()
                fps = frames / max(now - t_start, 1e-6)

                obs = tracker.process(frame)
                lost_frames = 0 if obs.detected else lost_frames + 1

                gesture_out = engine.update(obs)

                if (
                    gesture_out.should_apply
                    and gesture_out.volume_delta is not None
                    and (now - last_apply_time) >= volume_step_sec
                ):
                    target_volume = _clamp01(
                        current_volume + (gesture_out.volume_delta * volume_gain)
                    )
                    if abs(target_volume - current_volume) >= 1e-4:
                        current_volume = target_volume
                        last_apply_time = now

                        if config.DRY_RUN:
                            print(
                                f"[DRY_RUN] {gesture_out.state.value} "
                                f"delta={gesture_out.volume_delta:+.3f} -> vol={current_volume:.0%}"
                            )
                        elif audio is not None and hasattr(audio, "set_volume"):
                            audio.set_volume(current_volume)

                if show_hud:
                    hud_frame = draw_hud(
                        frame,
                        obs,
                        gesture_out,
                        fps=fps,
                        alpha=tracker.alpha,
                        volume=current_volume,
                        dry_run=config.DRY_RUN,
                        lost_frames=lost_frames,
                    )
                    cv2.imshow(config.WINDOW_NAME, hud_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("["):
                        tracker.alpha = max(0.05, round(tracker.alpha - 0.05, 2))
                    elif key == ord("]"):
                        tracker.alpha = min(0.95, round(tracker.alpha + 0.05, 2))
                    elif key == ord("r"):
                        tracker.reset()
                        engine.reset()
                else:
                    time.sleep(0.001)
    finally:
        tracker.close()
        if audio is not None and hasattr(audio, "close"):
            audio.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()