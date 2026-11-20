from dataclasses import dataclass
from enum import Enum, auto
from time import monotonic, sleep
from collections import deque

from icecream import ic

ic.disable()
tick_count = 200_000
fps = 30.0


class PomodoroStatus(Enum):
    WORK = auto()
    SHORT_BREAK = auto()
    PAUSED = auto()


@dataclass
class PomodoroConfig:
    work_duration: int
    break_duration: int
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

    def update(self, toogle_pause: bool = False):
        now = monotonic()
        time_elapsed: float = now - self.status_enter_time

        if toogle_pause:
            if self.status != PomodoroStatus.PAUSED:
                self.pause_start_time = monotonic()
                self.status = PomodoroStatus.PAUSED
            else:

        
        if self.status == PomodoroStatus.WORK:
            if time_elapsed >= self.config.work_duration:
                return self.transition_to(PomodoroStatus.SHORT_BREAK)
            
        if self.status == PomodoroStatus.SHORT_BREAK:
            if time_elapsed >= self.config.break_duration:
                return self.transition_to(PomodoroStatus.WORK)


def main() -> None:
    """It is the starting function. From it you can understand a basic flow of the whole program"""
    duration_config = PomodoroConfig(work_duration=4, break_duration=1)
    pomodoro = Pomodoro(status=PomodoroStatus.WORK, duration_config=duration_config)

    time_needed_fps: float = 1 / fps
    t_last_tick = 0.0
    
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


if __name__ == "__main__":
    main()
