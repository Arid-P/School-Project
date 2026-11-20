# Phase 1: Real-Time Python Mechanics & State Design

## Goal
- Complete all the atoms in  

## What I built
- Nothing yet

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

- **``:** 

- **``:** 

- **``:** 


## What I struggled with
- Nothing yet

## Open questions / revisit later
- None