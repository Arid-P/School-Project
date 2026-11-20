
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
