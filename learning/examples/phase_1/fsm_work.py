from dataclasses import dataclass
from enum import Enum, auto
import time


class OvenState(Enum):
    IDLE = auto()
    TOASTING = auto()
    COOLING = auto()


@dataclass
class OvenConfig:
    toast_duration: float = 2.0  # seconds to toast
    cool_duration: float = 1.0  # seconds to cool down


class OvenFSM:
    def __init__(self, config: OvenConfig) -> None:
        self.config: OvenConfig = config
        self.state: OvenState = OvenState.IDLE
        self.state_enter_time: float = time.monotonic()

    def transition_to(self, next_state: OvenState) -> None:
        # 1. Exit actions for the old state
        self._on_exit(self.state)

        # 2. State switch & timer reset
        old_name = self.state.name
        self.state = next_state
        self.state_enter_time = time.monotonic()
        print(f"[FSM] Transition: {old_name} -> {self.state.name}")

        # 3. Entry actions for the new state
        self._on_enter(self.state)

    def _on_enter(self, state: OvenState) -> None:
        if state == OvenState.TOASTING:
            print("  >> Heating coils ON (RED)")
        elif state == OvenState.COOLING:
            print("  >> Heating coils OFF, Exhaust fan ON")
        elif state == OvenState.IDLE:
            print("  >> System ready. Coils and fan OFF.")

    def _on_exit(self, state: OvenState) -> None:
        if state == OvenState.TOASTING:
            print("  >> Toaster pop sound: *DING!*")

    def update(self, start_button_pressed: bool) -> None:
        now = time.monotonic()
        time_in_state = now - self.state_enter_time

        # --- State 1: IDLE ---
        if self.state == OvenState.IDLE:
            if start_button_pressed:
                self.transition_to(OvenState.TOASTING)

        # --- State 2: TOASTING (Timer driven) ---
        elif self.state == OvenState.TOASTING:
            if time_in_state >= self.config.toast_duration:
                # Timer expired -> move to cool down
                self.transition_to(OvenState.COOLING)

        # --- State 3: COOLING (Timer driven) ---
        elif self.state == OvenState.COOLING:
            if time_in_state >= self.config.cool_duration:
                # Cooled down -> back to ready
                self.transition_to(OvenState.IDLE)


# ==========================================
# How to actually USE the class in a loop:
# ==========================================
if __name__ == "__main__":
    # 1. Instantiate config and FSM
    config = OvenConfig(toast_duration=1.5, cool_duration=0.8)
    oven = OvenFSM(config)

    print("=== Starting Real-Time Loop ===")

    # We will simulate 30 ticks (~100ms each)
    for tick in range(30):
        # Simulate pressing the start button only on tick 3
        button_pressed: bool = tick == 3

        if button_pressed:
            print(f"[Tick {tick}] User pressed START button!")

        # Drive the state machine for this tick
        oven.update(start_button_pressed=button_pressed)

        # Print current status
        now = time.monotonic()
        elapsed = now - oven.state_enter_time
        print(
            f"[Tick {tick:02d}] Current State: {oven.state.name:<8} | Time in State: {elapsed:.2f}s"
        )

        time.sleep(0.1)  # 100ms loop pacing
