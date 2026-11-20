from enum import Enum, auto
import time


class TurretState(Enum):
    PATROL = auto()
    TARGET_LOCKED = auto()


class SentryTurret:
    def __init__(self, lock_duration: float = 3.0) -> None:
        self.state: TurretState = TurretState.PATROL
        self.lock_duration: float = lock_duration
        self.state_enter_time: float = time.monotonic()

    def transition_to(self, next_state: TurretState) -> None:
        print(f"[FSM] Exit {self.state.name} -> Enter {next_state.name}")
        self.state = next_state
        self.state_enter_time = time.monotonic()

    def update(self, target_detected: bool) -> None:
        now = time.monotonic()
        elapsed = now - self.state_enter_time

        if self.state == TurretState.PATROL:
            if target_detected:
                self.transition_to(TurretState.TARGET_LOCKED)

        elif self.state == TurretState.TARGET_LOCKED:
            if not target_detected:
                # Target lost before lock timer expired
                self.transition_to(TurretState.PATROL)
            elif elapsed >= self.lock_duration:
                print(">> FIRE ROCKETS! Target locked for full duration. <<")
                self.transition_to(TurretState.PATROL)
