lazy import sys
lazy import pytest

from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic, sleep
from collections import deque

from icecream import ic

ic.disable()
tick_count = 20
fps = 30.0


class PomodoroStatus(Enum):
    WORK = auto()
    SHORT_BREAK = auto()
    PAUSED = auto()


@dataclass
class PomodoroConfig:
    work_duration: float
    break_duration: float
    target_fps: float = fps


class Pomodoro:
    def __init__(self, status: PomodoroStatus, duration_config: PomodoroConfig) -> None:
        self.status: PomodoroStatus = status
        self.config: PomodoroConfig = duration_config
        self.status_enter_time: float = monotonic()
        self.last_times: deque[float] = deque(maxlen=100)

    def average_fps(self) -> float:
        if len(self.last_times) > 0:
            dt_bar: float = sum(self.last_times) / len(self.last_times)
            if dt_bar > 0:
                return 1 / dt_bar

        return 0.0

    def transition_to(self, new_status: PomodoroStatus) -> None:
        print(f"\tSwitching from {self.status} to {new_status}")
        self.status = new_status
        self.status_enter_time = monotonic()

    def update(self, toggle_pause: bool = False) -> None:
        now: float = monotonic()

        if toggle_pause:  # You toggle a switch
            if self.status != PomodoroStatus.PAUSED:  # Entering PAUSED
                self.previous_status = self.status
                self.pause_start_time = now
                self.status = PomodoroStatus.PAUSED
                print("  >> [PAUSED]")
                return
            else:  # Resuming from PAUSED
                pause_duration = now - self.pause_start_time
                self.status_enter_time += pause_duration
                self.status = self.previous_status
                print(f"  >> [RESUMED -> {self.status.name}]")
                return

        # 2. While paused, do not advance state transitions
        if self.status == PomodoroStatus.PAUSED:
            return

        # 3. Normal timer-driven transitions for WORK and SHORT_BREAK
        time_elapsed = now - self.status_enter_time
        if self.status == PomodoroStatus.WORK:
            if time_elapsed >= self.config.work_duration:
                return self.transition_to(PomodoroStatus.SHORT_BREAK)

        elif self.status == PomodoroStatus.SHORT_BREAK:
            if time_elapsed >= self.config.break_duration:
                return self.transition_to(PomodoroStatus.WORK)


def main() -> None:
    """It is the starting function. From it you can understand a basic flow of the whole program"""
    duration_config = PomodoroConfig(work_duration=4, break_duration=1)
    pomodoro = Pomodoro(status=PomodoroStatus.WORK, duration_config=duration_config)

    time_needed_fps: float = 1 / fps
    t_last_tick = monotonic()

    for tick in range(tick_count):
        now = monotonic()
        elapsed: float = now - pomodoro.status_enter_time

        print(
            f"[Tick {tick:02d}] Current Status: {pomodoro.status.name:<8} | FPS = {pomodoro.average_fps():.2f} | Time in Status: {elapsed:.2f}s"
        )
        ic(f"Time in Status: {elapsed:.2f}s")

        pomodoro.update()
        # print(f"| {time_extra_fps = }")
        t_now = monotonic()
        dt = t_now - t_last_tick
        t_last_tick = t_now

        pomodoro.last_times.append(dt)

        time_extra_fps: float = time_needed_fps - dt
        sleep(time_extra_fps if time_extra_fps > 0 else 0)


# --- Pytest Test Functions ---
# Implemented by AGY
def test_initial_state():
    cfg = PomodoroConfig(work_duration=2, break_duration=1)
    pomo = Pomodoro(PomodoroStatus.WORK, cfg)
    assert pomo.status == PomodoroStatus.WORK


def test_pause_and_resume():
    cfg = PomodoroConfig(work_duration=2, break_duration=1)
    pomo = Pomodoro(PomodoroStatus.WORK, cfg)

    # Toggle pause on
    pomo.update(toggle_pause=True)
    assert pomo.status == PomodoroStatus.PAUSED

    # Toggle pause off
    pomo.update(toggle_pause=True)
    assert pomo.status == PomodoroStatus.WORK


def test_work_to_break_transition():
    cfg = PomodoroConfig(work_duration=0.1, break_duration=0.1)
    pomo = Pomodoro(PomodoroStatus.WORK, cfg)

    sleep(0.12)  # wait past work_duration
    pomo.update()
    assert pomo.status == PomodoroStatus.SHORT_BREAK


if __name__ == "__main__":
    main()
