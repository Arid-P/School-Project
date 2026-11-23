
---

## Atom RTM-01.02 Verification (`time.monotonic` vs `time.time`)
**Date:** 2026-11-20

### Statements
1. `time.monotonic()` returns the exact number of seconds elapsed since January 1, 1970 UTC.
2. If a background NTP synchronization pulls the system clock backward by 500ms to correct local clock drift, a loop measuring delta-time with `time.monotonic()` will not be affected.
3. If you are building a countdown timer that beeps after 10 seconds of gameplay, comparing `time.time() - start_time >= 10.0` is safer than using `time.monotonic()` because `time.time()` is synchronized with standard atomic time servers.

### Learner Response (Verbatim)
`f, t, f`

### Evaluation
- **Statement 1:** Correct (Answered: False | Key: False — epoch time is `time.time()`; monotonic reference point is arbitrary/boot-based).
- **Statement 2:** Correct (Answered: True | Key: True — monotonic timer is strictly non-decreasing and immune to NTP step adjustments).
- **Statement 3:** Correct (Answered: False | Key: False — intervals/countdowns must use `time.monotonic()`; wall-clock sync can corrupt interval calculations).

**Outcome:** RTM-01.02 Achieved (Pass).

---

## Atom RTM-01.03 Verification (Frame Delta & FPS Calculation)
**Date:** 2026-11-20

### Questions / Challenge
1. **Bug Hunt:** What critical runtime error will occur in the snippet below under high CPU load or extremely tight loops, and what is the standard 1-line guard against it?
```python
t_now = time.monotonic()
dt = t_now - t_last
fps = 1.0 / dt
t_last = t_now
```
2. **Loop Pacing Math:** Suppose your simulation loop is aiming for a strict target rate of **30 FPS**. Each frame takes 12 milliseconds ($0.012\text{s}$) to process. How many milliseconds must your loop sleep at the end of the tick to maintain 30 FPS?
3. **Smoothing Behavior:** If you increase $\alpha$ from `0.05` to `0.90` in your EMA calculation, does the displayed FPS become **more stable (slower to react)** or **more jittery (faster to react)**?

### Learner Response (Verbatim)
1. `the dt > 0 test`
2. `For 30 fps, the net time for work is 32 ms, but a process takes 12 ms, so 20 ms sleep time.`
3. `more jittery as now the % of fps_inst increase, and fps_inst result in jitteryness`

### Evaluation
- **Question 1:** Correct. `dt == 0.0` causes `ZeroDivisionError: float division by zero`. Guarding with `if dt > 0:` prevents the crash.
- **Question 2:** Correct logic. Target frame period for 30 FPS is $1/30 \approx 33.3\text{ ms}$. Sleep needed is $33.3\text{ ms} - 12\text{ ms} \approx 21.3\text{ ms}$ (learner approximated frame budget at ~32ms $\rightarrow$ 20ms sleep).
- **Question 3:** Correct. Higher $\alpha$ weighs the noisy instantaneous frame delta at 90%, causing jitter.

**Outcome:** RTM-01.03 Achieved (Pass).

---

## Atom RTM-01.04 Verification (Finite State Machine in OOP)
**Date:** 2026-11-21

### Questions / Challenge
1. **State Bug Analysis:** In the following code, what subtle bug happens if `transition_to()` does not update `self.state_enter_time`?
```python
def transition_to(self, new_state: TurretState):
    self.state = new_state
```
2. **FSM Code Challenge:** Write a complete minimal class `TrafficLight` with states `GREEN` and `RED`:
   - `GREEN` must automatically transition to `RED` after 2.0 seconds.
   - `RED` must automatically transition to `GREEN` after 1.0 second.
   - Include `__init__`, `transition_to`, and an `update()` method that performs the timer checks.

### Learner Response (Verbatim)
1. `If state_enter_time isnt updated then the elapsed time wll be incorrect as elapsed time is time spend in a singkle state, buton not updating it, the elapsed time becomes the total time fo rthe which th FSM has been active for. The next update call the elapsed time will be completely wrong, so it will break from thqat point on.`
2. Code created in `learning/examples/traffic_fsm.py` (initially had consecutive `if` cascade causing 0-duration RED, fixed with `elif` and `return self.transition_to(...)`).

### Evaluation
- **Question 1:** Correct. Failing to reset `state_enter_time` causes immediate false timeouts in subsequent states.
- **Challenge 2:** Correct. Bug diagnosed and fixed. Script verified live: GREEN runs for ~2.1s, transitions to RED, RED runs for ~1.2s, transitions back to GREEN.

**Outcome:** RTM-01.04 Achieved (Pass).

---

## Atom RTM-01.05 Verification (Sliding Windows via `deque`)
**Date:** 2026-11-21

### Questions / Challenge
1. **Complexity Check:** What is the Big-O time complexity of `list.pop(0)` versus `deque.popleft()`?
2. **Edge Case Guard:** If you calculate rolling average using `avg = sum(window) / len(window)`, what runtime exception can occur on tick 0 if the loop runs before any samples are added, and how do you write the safe 1-liner?
3. **Trace the Output:** What does `list(d)` print after this code runs?
```python
from collections import deque

d = deque([1, 2, 3], maxlen=3)
d.append(4)
d.append(5)
print(list(d))
```

### Learner Response (Verbatim)
1. `O(n), O(1)`
2. `ZeroDivisionError. Just check if window or if len(window) > 0`
3. `[3, 4, 5]`

### Evaluation
- **Question 1:** Correct ($O(N)$ vs $O(1)$).
- **Question 2:** Correct (`ZeroDivisionError`; guarded via `if window` or ternary `sum(window)/len(window) if window else 0.0`).
- **Question 3:** Correct (`[3, 4, 5]`).

**Outcome:** RTM-01.05 Achieved (Pass).

---

## Phase 1 Capstone Build Verification (`practice/phase1_pomo_fsm.py`)
**Date:** 2026-11-23

### Build Specification & Acceptance Criteria
1. Configuration using `@dataclass`.
2. Monotonic loop pacing and instantaneous $dt$.
3. FSM with `WORK`, `SHORT_BREAK`, and `PAUSED` states using baseline shift for pause resumption.
4. Moving average loop frequency via `deque(maxlen=100)`.
5. 3 unit test cases executed via `pytest`.

### Verification Output
Command: `uv run pytest learning/practice/phase1_pomo_fsm.py`
```text
============================= test session starts ==============================
platform linux -- Python 3.15.0rc2, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/hp/school_project
configfile: pyproject.toml
collecting ... collected 3 items                                                              

learning/practice/phase1_pomo_fsm.py ...                                 [100%]

============================== 3 passed in 0.23s ===============================
```

**Outcome:** Capstone Build Cleared & Phase 1 Complete (Pass).
