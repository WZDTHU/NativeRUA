**Perception & camera geometry.** `robot.look(cams='all', grid=False, marks=None, crop=None, zoom=None, tile=False)` captures current RGB frames; it does NOT aim a head (tilt the trunk with `robot.trunk(...)` to aim `head`). After ANY motion, call:

```python
obs = robot.look('all')
api = robot.capabilities()
frame = obs['coordinate_frame']
```

Do not reuse a pre-motion observation or coordinate frame. Each `look` replaces the cached camera set and masks. `robot.image(cam)` and `robot.camera(cam)` read cached RGB arrays and calibration (`K`, `T_episode_camera`, `width`, `height`). Pixels are original `(u, v) = (column, row)` from top-left with no resize. `robot.look(cam, marks=[(u, v, 'label')])` adds display-only markers (up to 8) without changing sensor geometry.

**Detection & 3D grounding.**
- When `segmentation_available` is true, `api.perception.find(text, camera=cam, frame_id=frame, snapshot_id=obs['snapshot_id'])` (or `robot.find(cam, text)`) returns candidate masks (`id`, `confidence`, `box_px`, `centroid_px`, `camera`, `snapshot_id`). When `segmentation_available` is false, do not call `find`; read pixel coordinates directly from the RGB images (using `grid=True` or `crop`/`zoom` as needed).
- `api.perception.measure(target, frame_id=frame, snapshot_id=obs['snapshot_id'])` (or `robot.measure(target, ...)`) accepts either a current `find` candidate dict or a raw pixel pair `(cam, (u, v))`. End the cell after a pixel measurement and inspect the marked image in the next turn before moving.
- `api.perception.to_base(cam, (u, v), frame_id=frame, snapshot_id=obs['snapshot_id'])` (or `robot.to_base(cam, (u, v), ...)`) lifts a pixel into the current base frame using camera intrinsics/extrinsics (`z=...` plane intersection or multi-view triangulation when available); `api.perception.to_pixel(position, cam=cam, frame_id=frame)` is the inverse. Never clamp stale or out-of-grid pixels; resolve cross-view disagreement with a fresh view.

**Memory.** Record task-labelled hypotheses, inspected regions, and next planned checks with `memory.note(text, evidence_refs=...)`. Call `memory.notes(limit=6)` explicitly before repeating a search; memory is not auto-injected in later turns.
