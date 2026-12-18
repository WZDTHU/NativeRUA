# 4. Seeing and measuring

There are NO depth pictures (depth=False). 3-D positions come from the colour pictures and the
calibrated camera models alone:
- **Multi-view ray triangulation (`pair=`)**: `robot.to_world('left', (x1, y1), pair=('right', (x2, y2)))`
  triangulates the exact 3-D point where two cameras' rays meet and reports the ray separation in mm
  (under 5 mm confirms both pixels are the same physical feature). ALWAYS use `pair=` for elevated or
  below-counter handles, knobs, buttons, drawer bars, and door edges!
- **Multi-view outline hull (`robot.measure`)**: intersects outlines across `left`, `right`, and `wrist`.
- **Plane intersection (`z=`)**: `robot.to_world(cam, (x, y), z=0.92)` intersects the pixel's ray with a known horizontal plane.

A good order of work:
1. **Look.** `robot.look('all', tile=True)` puts the three cameras side by side in one picture.
   `robot.look('left', grid=True)` draws a pixel grid. To read a pixel you will point at, enlarge
   the region around it: `robot.look('left', crop=(x0, y0, x1, y1), zoom=3)`; the labels on an
   enlarged picture are still full-picture pixels, so pass what you read as it is.
2. **Find.** `robot.find('left', 'red mug')` returns every instance, best first. The words find by
   appearance: "left", "second" or "nearest" do not pick an instance - choose among the masks by
   their centroids, or point at the one you mean: `robot.find('left', at=(412, 233))`. Points
   (`labels` 1 on it, 0 not on it) or a `box` separate touching things. A name that finds nothing
   or something else may be one `find` does not know: say what it looks like instead
   (`'brown oval food'`, `'clear plastic box'`) or point at it. Check outlines with
   `robot.look('left', masks=[m1, m2])` before acting on them.
3. **Measure.** `robot.measure('red mug')` outlines it in every camera that sees it and merges
   their points; `robot.measure(mask)` (or `('left', (x, y))`) starts from one outline and finds
   the same object in the other cameras. Words measure the best match and list the other matches
   with their positions: measure the one you mean by a Mask or a pixel.
4. **Measure again from close by** when it matters: before a grasp, and whenever the Thing says it
   was seen by one camera only. Seen from one side, the far half of an object is hidden, so its
   centre comes out toward the camera by up to half its depth and its footprint is too short. Bring
   the wrist camera 25-35 cm above it, pointing down (or in front of it, pointing at it), and
   `robot.measure(thing)`: the wrist view shows its top and outline.
5. **Check before committing** a motion near objects and fixtures: draw the target -
   `robot.look('wrist', marks=[('world', xyz, 'target')])` - or ask `robot.to_pixel(xyz, cam)`.

Fixtures (doors, handles, drawers, knobs, buttons, the counter): to locate an elevated or below-counter
handle, knob, button, or door edge accurately without depth, find its pixel in two cameras (e.g. `left` and
`right`, or `left` and `wrist`) using `robot.look(..., crop=..., grid=True)` and triangulate with
`robot.to_world('left', (x1, y1), pair=('right', (x2, y2)))`! Calling `to_world(cam, (x, y))` without `pair=`
or `z=` on an unmeasured fixture may fall back to the counter plane `z=0.92`.

Good to know:
- Everything reads the CURRENT pictures. After anything moved, positions from before are stale:
  `robot.measure(thing)` measures the object again near where it was.
- The left and right cameras ride on the base: after a drive they show the scene from the new
  place, and what was in view may be out of it. Positions stay in the start frame, so a Thing
  measured before the drive keeps its coordinates as long as nothing moved it.
- The robot's own pixels are left out of measurements. An object behind or under the arm is
  partly hidden: lift the arm or move it aside (or `robot.home()`) before measuring there. A held
  object measures badly; work out where it is from the gripper.
- Read the ⚠ and notes of every Thing before using it: few depth points, one view, other matches.
- See-through things (clear plastic boxes and lids, glass) do not show in the depth picture: their
  pixels carry the depth of what lies behind or under them, so they measure flat, at the height of
  the surface they stand on, and the Thing warns of it. Judge their walls and rim from the colour
  pictures: `robot.to_world(cam, (x, y), pair=(cam2, (x2, y2)))` triangulates a corner seen by two
  cameras.
- A mask is the best match for the words, not proof of identity: a low score, an odd place or a
  size that does not fit means it found something else. Kitchens hold many look-alike things
  (several cabinets, doors, drawers, bowls): check with `robot.look(cam, masks=[...])` that the
  outline is the one the instruction means.
- `robot.to_world(cam, (x, y))`: `mm per pixel` is how far a one-pixel slip moves the point; near
  an edge the depth may belong to what lies behind. With `z=0.95` it is where the pixel's ray
  meets the plane z = 0.95 (use it when you know the height). With `pair=(cam2, (x2, y2))` - the
  same point seen in a second camera - it triangulates and reports how far apart the two rays pass:
  more than about 5 mm means the two pixels are not the same point.
- `robot.image(cam)` gives the raw RGB picture for your own analysis (colours, cv2); `robot.depth` is disabled.
