import time

t_last: float = time.monotonic()
smoothed_fps: float = 0.0  # As we start from nothing

alpha: float = 0.1
sleep_time: float = 0.0167  # time to simulate ~16ms work (~60 FPS target)

for tick in range(35):
    time.sleep(sleep_time)

    t_now: float = time.monotonic()
    dt: float = t_now - t_last
    t_last: float = t_now

    # To protect against the case when dt == 0, not when dt < 0
    if dt > 0:  
        inst_fps: float = 1.0 / dt

        if smoothed_fps == 0.0:
            smoothed_fps = inst_fps  # warm up initial value
        else:
            smoothed_fps = (alpha * inst_fps) + ((1.0 - alpha) * smoothed_fps)

    print(
        f"tick {tick}: dt={dt:.4f}s | inst_fps={inst_fps:.1f} | smooth_fps={smoothed_fps:.1f}"  # type: ignore
    )
