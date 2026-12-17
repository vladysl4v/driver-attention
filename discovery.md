# Hysteresis (Why Alerts Don't Flicker)

## 1. The Thermostat Analogy
Suppose a heater has **one single cutoff (20°C)**:
- Room is `19.9°C` → Heater turns **ON**
- 2 seconds later, room hits `20.1°C` → Heater turns **OFF**
- 2 seconds later, room cools to `19.9°C` → Heater turns **ON**
- It clicks **ON-OFF-ON-OFF** forever right around 20°C.

**The fix (Hysteresis):** Use **two different cutoffs** — one to turn ON (`19°C`), a different one to turn OFF (`21°C`):
- Drops to `19°C` → turns **ON**, and *stays* ON until it reaches `21°C`.
- Hits `21°C` → turns **OFF**, and *stays* OFF until it drops back to `19°C`.

## 2. Same Problem with Camera Detections
AI detection scores bounce around the confidence threshold every frame (e.g., `0.52`, `0.48`, `0.51`, `0.49` at 30 FPS). With a single cutoff, the alarm stutters ON/OFF constantly.

**Why not a strict consecutive counter?**
If you required 45 frames in a row with zero misses, a single dropped frame at frame 44 would reset the timer to 0 and the alarm might never fire.

**The fix (Sliding Window + Hysteresis):**
1. Every frame, append `1` (phone detected) or `0` (not detected) to a rolling buffer of the last **45 frames** (~1.5 s at 30 FPS — oldest frame drops off).
2. Calculate the percentage of `1`s in that window:
   $$\text{ratio} = \frac{\text{frames with phone}}{45}$$
3. Apply two thresholds (hysteresis) to that percentage:
   - **Turn ALARM ON:** `ratio >= 70%` (phone seen in at least ~32 of the last 45 frames) → missing a few frames does **not** reset it.
   - **Turn ALARM OFF:** `ratio <= 20%` (phone seen in fewer than ~9 of the last 45 frames) → a single noisy false positive does **not** keep it stuck ON.

Implemented cleanly in Python with `collections.deque(maxlen=45)`.

## 3. Cool Implementation Detail: `collections.deque(maxlen=N)`
- A `deque` with `maxlen` is a **fixed-size rolling buffer**: appending a new frame automatically drops the oldest one in $O(1)$ time.
- With `maxlen=45` (1.5 s at 30 FPS), it always holds only the last 45 frames with **constant memory** and zero manual list slicing.
