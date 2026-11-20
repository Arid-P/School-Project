import time

# --- Case 1: Wall Clock (DO NOT USE FOR INTERVALS) ---
wall_start = time.time()
print(f"{wall_start = :.3f}\n")

# Suppose NTP steps the system clock back 2 seconds during this pause...
# dt = time.time() - wall_start  <-- could be negative!

# --- Case 2: Monotonic Timer (CORRECT FOR LOOPS) ---
t0 = time.monotonic()
time.sleep(0.05)  # simulate 50ms of work
elapsed = time.monotonic() - t0

print(f"Elapsed: {elapsed:.3f}s")  # strictly positive, stable
