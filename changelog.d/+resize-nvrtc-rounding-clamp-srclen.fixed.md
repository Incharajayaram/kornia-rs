- CUDA `resize`'s nearest-neighbor kernel now rounds coordinates with `roundf`
  instead of `+ 0.5` then truncating, matching the CPU's `round()` exactly at
  source widths/heights at or beyond `2^23` (previously off by one pixel at
  that scale).
- CUDA `resize`'s bilinear kernel (and the fused bilinear+normalise kernel)
  now clamp the post-cast index to `src_w - 1` / `src_h - 1`, fixing a
  one-past-the-end read at source dimensions at or beyond `2^24`.
- Same-size CUDA `resize` calls now short-circuit to a device-to-device copy
  before any coordinate math, fixing both an out-of-bounds read at
  destination dimensions at or beyond `2^24` and a validation gap where only
  `dst`'s length, not `src`'s, was checked against the requested size.
