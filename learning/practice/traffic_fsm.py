from enum import Enum, auto
from dataclasses import dataclass
from time import monotonic, sleep

from icecream import ic  # for debuggig

ic.disable()


class LightState(Enum):
    GREEN = auto()
    RED = auto()


@dataclass
class LightDurationConfig:
    green_duration: float
    red_duration: float


class TrafficLight:
    def __init__(self, duration: LightDurationConfig):
        self.state = LightState.GREEN
        self.duration = duration
        self.state_ener_time = monotonic()

    def transition_to(self, new_state: LightState):
        print(f"Switching from {self.state} to {new_state}")
        self.state = new_state
        self.state_ener_time = monotonic()

    def update(self):
        sleep(0.3)  # PLaceholder otherwise the tick_count was very high like 1100

        time_elapsed = monotonic() - self.state_ener_time
        ic(monotonic(), self.state_ener_time, time_elapsed)

        if self.state == LightState.GREEN:
            if time_elapsed >= self.duration.green_duration:
                return self.transition_to(LightState.RED)

        elif self.state == LightState.RED:
            if time_elapsed >= self.duration.red_duration:
                return self.transition_to(LightState.GREEN)


def main() -> None:
    """It is the starting function. From it you can understand a basic flow of the whole program"""
    tick_count = 15
    duration = LightDurationConfig(green_duration=2.0, red_duration=1.0)

    traffic_light = TrafficLight(duration=duration)

    for tick in range(tick_count):
        now = monotonic()
        elapsed = now - traffic_light.state_ener_time
        print(
            f"[Tick {tick:02d}] Current State: {traffic_light.state.name:<8} | Time in State: {elapsed:.2f}s"
        )
        ic(f"Time in State: {elapsed:.2f}s")

        traffic_light.update()


if __name__ == "__main__":
    main()
