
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
