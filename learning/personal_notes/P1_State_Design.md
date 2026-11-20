# Phase 1: Real-Time Python Mechanics & State Design

## Goal

Complete all the atoms in

## What I built

- A traffic light FSM.

## What actually clicked

- **`@dataclass`:** This is most useful when we use some data object. For it we have to write the `__init__`, `__repr__` and `__eq__` (comparing objects) method ourselves. This can become tedious and can also result in some error (due to human involvement). So `@dataclass` helps us to simply define what the data variable are, and it implements the mentioned methods automatically.
  
  ```python
  @dataclass
  class RetroShip:
      name: str
      shield: int = 100
      upgrades: list[str] = field(default_factory=list)
  ```

- **`time.time()`:** It is a depended on wall. It can be affected by the Network Time Protocol (NTP), Manual changes, etc. This can result in negative elapsed time, (`t_f - t_i - (-ve)` or `t_now < t_previous`). Simply a wall clock for the computer. This can be used for human, databases or log.

- **`time.monotonic()`:** It returns fractional seconds (time) from some fixed reference (arbitrary, fixed internal clock reference point) like time when the system booted up. This helps us solve the negative elapsed time problem. Use this for frame ates, timeouts, intervals, etc. This can still result in ($\delta{t} = 0.0$) as the clock in system increments in tick, and if process competes before the tick updates, and we calculate the difference we can get 0.

- **Frame Delta (𝑑𝑡) & FPS Calculation:**
  - In any real-time processing loop (simulation, video rendering, sensor polling), every cycle takes a slightly different amount of time due to CPU scheduling, GC pauses, or I/O, so we have a variable time difference:  
        $\delta{t}=t_{now} - t_{last}$.  
  - So our frame rate also changes rapidly every second, hence we calculate Instantaneous frequency (frames/ticks per second) is:  
        ${FPS}_{inst} = \frac{1}{\delta{t}}$ (for $\delta{t} > 0$)
  - Due to this rapid changing FPS, the visual can feel jittery or flickery. So to solve this we use a single-pole low-pass filter (Exponential Moving Average):  
        ${FPS}_{smooth} = \alpha \cdot {FPS}_{inst} + (1 - \alpha) \cdot {FPS}_{smooth}$
  - Here we include $\alpha$ percent of the instances frame, and rest the previous ones without saving many previous frames' data.
    - $\alpha \approx 0.1$: Responsive yet smooth (weighs the newest frame 10%, past 90%).
    - $\alpha \approx 0.01$:: Very sluggish, long-term average.
    - $\alpha \approx 1.0$:: No smoothing (raw instantaneous).

- **`Finite State Machine (FSM)`:**
  - It helps us to define particular state of an object directly instead of meddling with several flags (`if is_working and not is_paused and alert_timer_started: ...`).
  - Also, the change in the state iws done directly through a single method. According to the state other fields/variables are reset.
  - The architecture of a FSM uses `enum.Enum` (for type safety, readable logs). A `state_enter_time` field is managed which is updated when the object is crated or whenever the state is changed, it takes value form `time.monotonic()`. After every tick, the FSM calls `update()` method that checks the elapsed time and according to that it check and works.
  An example to best understand it would be:

    ```python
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

    ```

- **Sliding Windows via `collections.deque`:**
  - In Python, a list is a contiguous dynamic array. Calling pop(0) forces the CPU to shift all 100 remaining elements one slot to the left in memory. Doing this every frame in a 60 FPS loop causes unnecessary CPU churn and cache thrashing.
  - To solve this we use `deque` with the argument `maxlen=N`. This parameter helps us auto discard. E.g., consider `deque(maxlen=5)`, will give us a queue where at any instance maximum 5 elements can be present. So after reaching 5 elements, if a new element ia appended at the end, automatically pops the first item in $O(1)$ time.

- **`The Two Window Patterns`:**
  1. **Sample-Count Window (Fixed Size):** We use this when we have to say find average of last N values (ticks.frames).

        ```python
        from collections import deque

        window = deque(maxlen=5)
        for x in [10, 20, 30, 40, 50, 60, 70]:
            window.append(x)

        print(list(window))  # [30, 40, 50, 60, 70] (10 and 20 were auto-evicted)
        avg = sum(window) / len(window)  # 50.0
        ```

  2. **Time-Evicted Window (Fixed Duration):** Used when we want the values (frames) that occurred in last $T$ seconds, irrespective of whether it be 5 or 500.

        ```python
        from collections import deque
        import time

        # Store tuples of (timestamp, value)
        time_window = deque()
        MAX_AGE_SECONDS = 3.0

        def add_metric(val: float):
            now = time.monotonic()
            time_window.append((now, val))
            
            # Evict items older than MAX_AGE_SECONDS from the left
            while time_window and (now - time_window[0][0]) > MAX_AGE_SECONDS:
                time_window.popleft()  # O(1) eviction
        ```

## What I struggled with

- Nothing yet

## Open questions / revisit later

- None
