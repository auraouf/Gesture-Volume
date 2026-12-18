from dataclasses import dataclass
from enum import Enum
from src.tracker import HandObservation


class GestureState(Enum):
    IDLE = "IDLE"
    ARMING = "ARMING"
    SCRUBBING = "SCRUBBING"


@dataclass
class GestureOutput:
    state: GestureState
    volume_delta: float | None = None  # relative change in [-1.0, 1.0], or None
    anchor_y: float | None = None
    should_apply: bool = False


class GestureEngine:
    def __init__(
        self,
        pinch_enter_ratio: float = 0.32,
        pinch_exit_ratio: float = 0.42,
        pinch_arm_frames: int = 3,
        slide_deadzone: float = 0.02,
        slide_range_y: float = 0.35,
        lost_hand_grace_frames: int = 4,
    ) -> None:
        self.pinch_enter_ratio = pinch_enter_ratio
        self.pinch_exit_ratio = pinch_exit_ratio
        self.pinch_arm_frames = pinch_arm_frames
        self.slide_deadzone = slide_deadzone
        self.slide_range_y = slide_range_y
        self.lost_hand_grace_frames = lost_hand_grace_frames

        self.state = GestureState.IDLE
        self._arm_count = 0
        self._lost_count = 0
        self._anchor_y: float | None = None

    def reset(self) -> None:
        self.state = GestureState.IDLE
        self._arm_count = 0
        self._lost_count = 0
        self._anchor_y = None

    def update(self, obs: HandObservation) -> GestureOutput:
        # Handle missing hand with a short grace period before dropping the gesture
        if not obs.detected or obs.pinch_ratio is None or obs.index_tip is None:
            self._lost_count += 1
            if self._lost_count >= self.lost_hand_grace_frames:
                self.reset()
            return GestureOutput(state=self.state, anchor_y=self._anchor_y)

        self._lost_count = 0
        ratio = obs.pinch_ratio
        current_y = obs.index_tip[1]

        if self.state == GestureState.IDLE:
            if ratio <= self.pinch_enter_ratio:
                self._arm_count = 1
                self.state = GestureState.ARMING
            return GestureOutput(state=self.state)

        if self.state == GestureState.ARMING:
            if ratio <= self.pinch_enter_ratio:
                self._arm_count += 1
                if self._arm_count >= self.pinch_arm_frames:
                    self._anchor_y = current_y
                    self.state = GestureState.SCRUBBING
            else:
                self.reset()
            return GestureOutput(state=self.state, anchor_y=self._anchor_y)

        # SCRUBBING
        if ratio >= self.pinch_exit_ratio:
            self.reset()
            return GestureOutput(state=self.state)

        if self._anchor_y is None:
            self._anchor_y = current_y
            return GestureOutput(state=self.state, anchor_y=self._anchor_y)

        # Moving hand UP decreases y in image coords -> positive volume delta
        delta_y = self._anchor_y - current_y
        if abs(delta_y) < self.slide_deadzone:
            return GestureOutput(state=self.state, anchor_y=self._anchor_y)

        # Normalize to [-1.0, 1.0] based on comfortable vertical travel
        volume_delta = max(-1.0, min(1.0, delta_y / self.slide_range_y))
        # Re-anchor so subsequent frames only report incremental movement
        self._anchor_y = current_y

        return GestureOutput(
            state=self.state,
            volume_delta=volume_delta,
            anchor_y=self._anchor_y,
            should_apply=True,
        )