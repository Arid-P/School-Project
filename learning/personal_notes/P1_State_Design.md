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

- **`time.monotonic()`:** It returns fractional seconds (time) from some fixed reference (arbitrary, fixed internal clock reference point) like time when the system booted up. This helps us solve the negative elapsed time problem. Use this for frame ates, timeouts, intervals, etc

- **``:** 

- **``:** 

- **``:** 

- **``:** 


## What I struggled with
- Nothing yet

## Open questions / revisit later
- None