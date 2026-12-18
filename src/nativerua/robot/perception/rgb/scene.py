# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/vision/scene.py.
# Algorithm lineage and integration changes: docs/source-manifest.json.
"""Perception for one episode: outlines (``find``), 3-D measurement (``measure``), the surface
under a pixel (``to_world`` without z/pair) and the memory of measured objects.

Outlines come from the machine's shared segmenter service.  Every outline gets an episode-wide id and
is kept here with the camera model and arm readings of its picture, so a Mask that comes back
from a cell can be used even after the robot has moved (the cell may also have edited its
pixels: they are taken as given when they still fit the picture).

A measurement starts from one outline, finds the same object in the other cameras
(:mod:`.matching`) and intersects what they see (:mod:`.hull`).  Measured objects are remembered
by id: measuring a Thing again looks for it where it was last seen (or, when it was held, where
the gripper has taken it), keeps its id, and falls back on its earlier height when only one
camera sees it now.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from nativerua.robot.errors import Refused
from nativerua.robot.geometry import homogeneous
from nativerua.robot.control import ik
from nativerua.robot.control.chain import arm_chain
from nativerua.robot.geometry import rotation_of
from nativerua.robot.control.rig import ROBODOJO
from nativerua.robot.results import Mask
from nativerua.robot.results import MaskList
from nativerua.robot.results import Spot
from nativerua.robot.results import Thing
from nativerua.robot.state import CAMERAS
from nativerua.robot.state import ArmReading
from nativerua.robot.state import Snapshot
from nativerua.robot.control.rig import ARM_BASES
from nativerua.robot.control.rig import ARMS
from nativerua.robot.control.rig import GRASP_REACH
from nativerua.robot.control.rig import TABLE_Z
from nativerua.robot.perception.rgb import hull
from nativerua.robot.perception.cameras import HEIGHT
from nativerua.robot.perception.cameras import WIDTH
from nativerua.robot.perception.cameras import WRIST_FOCAL
from nativerua.robot.perception.cameras import WRIST_MOUNT
from nativerua.robot.perception.cameras import Camera
from nativerua.robot.perception.cameras import cameras_for
from nativerua.robot.perception.cameras import check_cam
from nativerua.robot.perception.cameras import wrist_pose
from nativerua.robot.perception.rgb.level_depth import level_depth
from nativerua.robot.perception.rgb.matching import MAX_PICTURE_SHARE
from nativerua.robot.perception.rgb.matching import MIN_PIXELS
from nativerua.robot.perception.rgb.matching import Matcher
from nativerua.robot.perception.rgb.matching import colour_gap
from nativerua.robot.perception.rgb.matching import colour_of
from nativerua.robot.perception.rgb.matching import iou
from nativerua.robot.perception.rgb.matching import parts
from nativerua.robot.perception.robotmask import fingers_mask
from nativerua.robot.perception.robotmask import label_name
from nativerua.robot.perception.robotmask import robot_labels
from nativerua.robot.perception.robotmask import robot_mask
from nativerua.robot.perception.rgb.segmenter import LocalGeometricSegmenter
from nativerua.robot.perception.rgb.segmenter import SegmentationError
from nativerua.robot.perception.rgb.segmenter import SegmentationUnavailable
from nativerua.robot.perception.spots import ON_ROBOT_PATCH
from nativerua.robot.perception.spots import mm_per_pixel_on_plane
from nativerua.robot.perception.spots import on_plane
from nativerua.robot.perception.spots import pixel_of

#: Text prompts: outlines scoring below this are dropped.
TEXT_MIN_SCORE = 0.25
#: Outlines of the words in the other cameras are candidates down to this score.
CANDIDATE_MIN_SCORE = 0.10
#: At most this many outlines per text prompt.
TEXT_MAX = 8
#: Other matches of the words are listed when they score at least OTHER_SCORE, or OTHER_SHARE of the
#: measured one's score when that is lower (weaker ones are mostly the table or the wall); at most
#: OTHER_MAX of them.
OTHER_SCORE = 0.4
OTHER_SHARE = 0.8
OTHER_MAX = 4
#: Two outlines overlapping more than this (intersection over union) are one.
SAME_OUTLINE_IOU = 0.85
#: Outlines kept for reuse by id (the oldest are forgotten).
KEEP_MASKS = 400
#: The log keeps the best this many outlines of each segmenter answer (score, box, area), weak ones too.
LOG_TOP = 3
#: An outline lying this much on the robot, with a score below ROBOT_SCORE, shows the robot.
ON_ROBOT = 0.5
ROBOT_SCORE = 0.5
# An object clicked at a pixel the robot covers (spots.ON_ROBOT_PATCH: the pixel, or more than half of the
# 5 x 5 pixels around it, in the robot's outline drawn without a margin) and not measured is reported as
# covered by that arm.  (R1: 33 of the 48 pixel measures that found nothing had the pixel on an arm in
# the head picture measured - in 12 the arm had moved there in the same cell - and printed "the outline
# does not reach the table" (26), "lies on the robot's own arm or gripper" (6) or "no footprint fits"
# (1); the 44 found with the pixel on an arm print as before.  Open R1: a block the arm had just moved
# over.)
#: With three views, one whose outline the shape explains less than this is left out; with two, flagged.
DISAGREE = 0.75
#: When the first camera sees all of an object and every other one only part of it (cut off by the
#: picture's edge or the robot), the others may not rule out the space the object hides from the first
#: camera: the standing reading runs along it, and an object standing up reads as one lying low and long
#: down the first camera's view.  Such a box is flagged when the others' outlines meet fewer than
#: CONFIRMED_MIN of the first one's rays, its footprint is LONG_ALONG times longer down that camera's
#: view than across it, and the first camera alone reads the object at least TALLER_RATIO times and
#: TALLER_BY (m) taller.  (Open R0/R1/R0-A: a 213 mm bottle standing in front of the head camera, seen
#: at the edge of the start-pose wrist pictures, read 18-94 mm high and 0.17-0.30 m long down the
#: head's view in 21 of 24 episodes, 7 of them with no warning; the head alone read it 170 mm high.
#: Colour outlines of those start pictures: 15-23% of the head's rays met.  R1, the printed boxes
#: replayed: 5 of 2880 measures from two or more cameras flagged.  Measuring from the first camera
#: alone instead read worse than the box in 10 of the 17 R1 cases a later clean measure could judge,
#: better in 3, so the box stays and the warning gives the other reading.)
CONFIRMED_MIN = 0.5
LONG_ALONG = 1.5
TALLER_RATIO = 1.5
TALLER_BY = 0.05
#: A measured object whose outline overlaps a remembered one's place this much (and has its colour) is it.
SAME_THING_IOU = 0.5
SAME_THING_COLOUR = 25.0
#: Looking for a remembered object: the outline must overlap its old place at least this much, or,
#: when that place was a one-camera guess, cover this share of it (or it this share of the outline)
#: and have the remembered colour.
REFIND_IOU = 0.25
REFIND_COVER = 0.6
#: A remembered object not found again, whose old place the robot covers more than REFIND_HIDDEN of in a
#: picture (drawn without a margin), is reported with the arm that covers it.  (R1: 18 of 839 re-measures
#: found nothing.  9 printed "nothing is where it was last measured (it moved?)" or "not where it was":
#: in 4 an arm covered 95-100% of the place in the head picture, in the other 5 at most 9%.  9 re-found
#: an outline that measured badly - "lies on the robot's own arm or gripper" (5), "an object of that
#: height does not fit" (3), "does not reach the table" (1): an arm covered 54-82% of the place in 4,
#: 0-43% in 5.  5 of the 8 covered ones were measured again later within 7 mm of where they had been.)
REFIND_HIDDEN = 0.5
#: A re-measured object this far (m) from where it was has moved.
MOVED = 0.015
#: An object read as hanging from its rim gets the note on how its top errs only from this height (m):
#: thinner ones are tiles, coins and blocks lying flat or tilted.  (R1: 20 of 98 such notes were for
#: things 2-22 mm high - tiles, coins, blocks, a bottle lying down, two 'bowls' measured 2 mm high;
#: bowls, cups and mugs read 30 mm high and more, in the Open tasks too.)
HANG_NOTE_MIN = 0.025
#: An outline whose footprint is longer than this (m) is a surface, not an object (the largest
#: objects on these tables are about 0.42 m long); one seen by one camera and narrower than THIN is
#: an edge or a line.
MAX_OBJECT = 0.5
THIN = 0.005
#: A spot from matching pictures and one from the outline there agree within this (m).
SPOT_AGREE = 0.005
#: the segmenter's outline for these words is the bare table top (with some flat things lying on it): a pixel
#: inside it is on the table, unless matching two cameras' pictures puts the surface there more than
#: RAISED (m) higher.  (Over the benchmark pictures, 2% of such pixels were on an object; outlining
#: and measuring whatever is under the pixel instead was wrong by over 1 cm for half of them.)
TABLE_WORDS = "floor"
TABLE_MIN_SCORE = 0.3
RAISED = 0.005
#: Bottom this close above the table top (m): it stands on the table.
ON_TABLE = 0.006
#: A stacked object's bottom is this close (m) to the top of what it rests on.
STACK_GAP = 0.012
#: A closed gripper whose grasp point is this close (m) to an object holds it.
HELD_GAP = 0.02
#: A close that holds carries the measured object it caught (see Scene.grasped): the motion driver's pick
#: when the grasp point is about there, else the one whose middle is nearest it - within CARRY_GAP (m) of
#: its extent (half its length across, half its height up or down).  A re-measure looks where the hand set
#: it down, and when nothing is there, takes the nearest outline of its words that shows no other Thing.
#: (Base test 10-28, before this: re-measures looked where the object had been measured; 181 found
#: nothing there and took the nearest outline of the words - 56 near where the hand had set it down, and
#: about 30 an object another Thing was measured at.)
CARRY_GAP = 0.03
#: What a gripper holds fills the middle of its own wrist camera's picture and hides what lies under
#: it, so those pixels say nothing about other objects.  segmenter outlines it from a click at the grasp
#: point; an outline covering more than HELD_MAX_SHARE of the picture is something else (the gripper
#: with it, or the table), and without an outline the space between the fingers stands in for it.
HELD_MAX_SHARE = 0.4
HELD_PAD_PX = 3
#: Hover advice: a wrist camera looking at the object's top from about 23 cm.  Best is the grasp point
#: over the object at pitch 60, HOVER_ABOVE (m) above its top and at least HOVER_MIN_Z: the camera then
#: looks straight down (measured 1.4 mm median, against 2.0 from 10 cm aside and 1.6 pointing down 9 cm
#: above it, whose pictures often cut the object off).  Poses are tried best first - over it, then
#: LOOK_ASIDE (m) to the arm's own side, then the lower LOOK_PITCHES, which reach farther - and the
#: first that the arm reaches while leaving LOOK_CLEAR of the object free in both the head and the
#: wrist picture is advised.  (Over an object near the robot's middle, the arm hides it from the head.)
HOVER_ABOVE = 0.15
HOVER_MIN_Z = 0.95
#: A big object is looked at from farther, where its top fills at most HOVER_SHARE of the wrist picture,
#: when an arm reaches that: from closer its outline covers more than MAX_PICTURE_SHARE, is dropped as the
#: table, and the object is matched by a part of it.  (Open R0/R1/R0-A: a box 0.22 m square, advised from
#: 23 cm, filled about half the picture; the next measure of it read a slice 10-38 mm wide in 8 of 11.
#: R1: 48 of 1017 advices were for objects that big, 37 of them over the cut; 31 now advise a farther
#: pose, and the other 17 are as before - no arm reaches farther, or it is within 5 mm.)
HOVER_SHARE = 0.25
LOOK_PITCHES = (60, 45, 30)
LOOK_ASIDE = 0.08
LOOK_CLEAR = 0.7
#: No arm reached a pose with its flange farther than 0.63 m from its base (600 random poses): farther
#: ones are not tried (a failing IK solve takes about 0.25 s).
ARM_SPAN = 0.64
#: An object that could reach this far (m) past a side no camera sees past gets a note, and a warning
#: from HIDDEN_WARN.
HIDDEN_NOTE = 0.01
HIDDEN_WARN = 0.02
#: Wrist cameras' readings run up to 0.2 below the real opening while squeezing.
SQUEEZE_LAG = 0.2
ORDER = ("head", "left_wrist", "right_wrist")


@dataclass
class View:
    """One camera picture with what is needed to reason about it in 3-D."""

    cam: str
    seq: int
    camera: Camera
    image: np.ndarray
    arms: dict[str, ArmReading]
    openings: dict[str, float] | None = None
    #: outlines what this wrist camera's own gripper holds (set while it holds something)
    outline_held: Callable[["View"], np.ndarray] | None = field(default=None, repr=False)
    _robot: np.ndarray | None = field(default=None, repr=False)
    _held: np.ndarray | None = field(default=None, repr=False)
    _blind: np.ndarray | None = field(default=None, repr=False)
    _lab: np.ndarray | None = field(default=None, repr=False)
    _table: np.ndarray | None = field(default=None, repr=False)  # bare table top (see TABLE_WORDS)

    @property
    def robot(self) -> np.ndarray:
        """Pixels showing the robot itself (bool H x W)."""
        if self._robot is None:
            self._robot = robot_mask(self.camera, self.arms, self.openings)
        return self._robot

    @property
    def held(self) -> np.ndarray | None:
        """Pixels showing what this wrist camera's own gripper holds (None when it holds nothing)."""
        if self.outline_held is None or getattr(self, "_computing_held", False):
            return None
        if self._held is None:
            self._computing_held = True
            try:
                self._held = self.outline_held(self)
            finally:
                self._computing_held = False
        return self._held

    @property
    def blind(self) -> np.ndarray:
        """Pixels that hide whatever lies behind them: the robot, and what its gripper holds."""
        if self._blind is None:
            held = self.held
            self._blind = self.robot if held is None else self.robot | held
        return self._blind

    @property
    def lab(self) -> np.ndarray:
        if self._lab is None:
            self._lab = cv2.cvtColor(self.image, cv2.COLOR_RGB2LAB)
        return self._lab

    def labels(self) -> np.ndarray:
        """The robot's parts in the picture (int H x W, 0 elsewhere; :meth:`arm_of` names a part's arm)."""
        return robot_labels(self.camera, self.arms, self.openings)

    @staticmethod
    def arm_of(label: int) -> str:
        return label_name(label).split()[0]

    def arm_mask(self, arm: str) -> np.ndarray:
        """Pixels showing that arm (bool H x W)."""
        return robot_mask(self.camera, {arm: self.arms[arm]}, self.openings)

    def fingers(self, arm: str) -> np.ndarray:
        """Pixels showing that arm's fingers (bool H x W)."""
        return fingers_mask(self.camera, self.arms, self.openings, arm=arm)


def views_of(snap: Snapshot, openings: dict[str, float] | None = None) -> dict[str, View]:
    cams = cameras_for(snap)
    return {name: View(name, snap.seq, cams[name], snap.images[name], snap.arms_in_pictures, openings)
            for name in cams if snap.images.get(name) is not None}


def _box_of(pixels: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(pixels)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def solid_points(center, size, yaw, is_round: bool, bottom: float, top: float) -> np.ndarray:
    """Corners of an object's bounding solid (box, or cylinder for a round one)."""
    cx, cy = float(center[0]), float(center[1])
    length, width = float(size[0]), float(size[1])
    if is_round:
        a = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        ring = np.stack([cx + 0.5 * length * np.cos(a), cy + 0.5 * length * np.sin(a)], axis=1)
    else:
        t = math.radians(yaw or 0.0)
        u = np.array([math.cos(t), math.sin(t)]) * 0.5 * length
        v = np.array([-math.sin(t), math.cos(t)]) * 0.5 * width
        ring = np.array([[cx, cy]]) + np.array([u + v, u - v, -u - v, -u + v])
    return np.concatenate([np.column_stack([ring, np.full(len(ring), bottom)]),
                           np.column_stack([ring, np.full(len(ring), top)])])


def silhouette(camera: Camera, points: np.ndarray) -> tuple[np.ndarray | None, float]:
    """Where points' convex hull appears in a camera's picture, and the share of them in the picture."""
    px, depth = camera.project(points)
    ahead = depth > 0.02
    if np.count_nonzero(ahead) < 3:
        return None, 0.0
    inside = ahead & (px[:, 0] >= -0.5) & (px[:, 0] <= camera.width - 0.5) & (px[:, 1] >= -0.5) \
        & (px[:, 1] <= camera.height - 0.5)
    region = np.zeros((camera.height, camera.width), np.uint8)
    poly = cv2.convexHull(np.round(px[ahead] * 16).astype(np.int32))
    cv2.fillConvexPoly(region, poly, 1, cv2.LINE_8, 4)
    return region > 0, float(inside.mean())


def _free_share(camera: Camera, points: np.ndarray, robot: np.ndarray) -> float:
    """Share of the points' convex hull that a picture shows clear of the robot (0 when some are behind
    the camera); the part outside the picture counts as hidden."""
    px, depth = camera.project(points)
    region, _ = silhouette(camera, points)
    if region is None or (depth <= 0.02).any():
        return 0.0
    area = cv2.contourArea(cv2.convexHull(px.astype(np.float32)))
    return min(1.0, np.count_nonzero(region & ~robot) / max(area, 1.0))


def _wrist_offset(pitch: float) -> tuple[np.ndarray, np.ndarray]:
    """(where a wrist camera sits from its grasp point, the way it looks), as world vectors, for a pose
    pointing away from the robot at this pitch."""
    turn = rotation_of(pitch, 0.0, 0.0)
    return turn @ (WRIST_MOUNT[:3, 3] - np.array([GRASP_REACH, 0.0, 0.0])), -(turn @ WRIST_MOUNT[:3, 2])


def _reaching(point, center, size) -> float | None:
    """How near a grasp point is to an object's middle against its extent (0: there, 1: as far as CARRY_GAP
    allows), or None when it is farther."""
    across, up = 0.5 * float(size[0]) + CARRY_GAP, 0.5 * float(size[2]) + CARRY_GAP
    d, dz = math.hypot(point[0] - center[0], point[1] - center[1]), abs(point[2] - center[2])
    return None if d > across or dz > up else math.hypot(d / across, dz / up)


def _box_gap(point, center, size, yaw) -> float:
    """Distance (m) from a point to an object's bounding box (0 inside)."""
    d = np.asarray(point, float) - np.asarray(center, float)
    t = math.radians(yaw or 0.0)
    u = d[0] * math.cos(t) + d[1] * math.sin(t)
    v = -d[0] * math.sin(t) + d[1] * math.cos(t)
    out = np.maximum(np.abs([u, v, d[2]]) - 0.5 * np.asarray(size, float), 0.0)
    return float(np.linalg.norm(out))


@dataclass
class _Target:
    """Where a measurement starts: one outline, and what else is known about the object."""

    mask: Mask
    view: View
    label: str
    text: str | None = None  # words that find it
    given: list[tuple[Mask, View]] | None = None  # outlines in other cameras chosen by the caller
    text_found: dict[str, list] = field(default_factory=dict)  # cam -> the segmenter's answer to the words
    clicks: list[np.ndarray] = field(default_factory=list)  # world points to click at in other cameras
    notes: list[str] = field(default_factory=list)
    click: tuple[float, float] | None = None  # the pixel the outline was clicked at, if it was
    place: np.ndarray | None = None  # a remembered object's solid where it was, when measuring it again


@dataclass
class _Record:
    """A measured object, as remembered for measuring it again."""

    thing: Thing
    text: str | None
    solid: np.ndarray  # corners of its bounding solid
    bottom: float
    height: float | None  # measured (two or more views), or remembered from such a measurement
    colour: np.ndarray | None
    yaw: float = 0.0  # direction of its long side (degrees)
    held_by: str | None = None
    set_down: bool = False  # a hand has carried it since it was measured: solid is where it let go


class Scene:
    #: the segmenter's words for the bare table top (see TABLE_WORDS)
    table_words = TABLE_WORDS

    def __init__(self, url: str = "local", *, log: Callable[[dict], None] | None = None, client: LocalGeometricSegmenter | None = None):
        self.log = log or (lambda event: None)
        self.sam = client or LocalGeometricSegmenter()
        try:
            health = self.sam.health()
        except SegmentationUnavailable as exc:
            raise RuntimeError(f"the segmenter service at {url} is not answering ({exc})") from None
        if not health.get("ok"):
            raise RuntimeError(f"the segmenter service at {url} is not ready: {health}")
        self.host = None
        self.masks: OrderedDict[int, tuple[Mask, View]] = OrderedDict()
        self._views: tuple[int, dict[str, View]] | None = None
        self.next_mask = 1
        self.next_thing = 1
        self.records: dict[int, _Record] = {}
        # per hand: Thing id -> the grasp pose its record's solid goes with (see grasped)
        self.carried: dict[str, dict[int, np.ndarray]] = {arm: {} for arm in ARMS}
        self._chains: dict[str, object] = {}
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="seg")
        #: the arms and the table (the host's motion rig, once bound)
        self.rig = ROBODOJO

    def bind(self, host) -> None:
        self.host = host
        self.rig = getattr(host, "rig", None) or self.rig

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self.sam.close()

    # -- pictures ----------------------------------------------------------------------------------
    def views(self) -> dict[str, View]:
        """The current pictures (cached per observation, so robot masks are drawn once)."""
        snap = self.host.snap
        if self._views is None or self._views[0] != snap.seq:
            views = self._pictures(snap)
            for arm in ARMS:
                view = views.get(f"{arm}_wrist")
                if view is not None and self._holding(arm):
                    view.outline_held = lambda v, arm=arm: self._held_region(arm, v)
            self._views = (snap.seq, views)
        return self._views[1]

    def _pictures(self, snap: Snapshot) -> dict[str, View]:
        """The pictures of an observation."""
        cal = snap.info.get("native_camera_calibration") if isinstance(getattr(snap, "info", None), dict) else None
        if isinstance(cal, dict) and cal:
            openings = self._openings(snap)
            out: dict[str, View] = {}
            for name, img in snap.images.items():
                if img is None:
                    continue
                frame = cal.get(name) or {}
                k, t_wc = frame.get("K"), frame.get("T_episode_camera")
                if k is not None and t_wc is not None:
                    h, w = img.shape[:2]
                    cam = Camera.from_cv(name, np.asarray(k, float), np.asarray(t_wc, float), w, h)
                    out[name] = View(name, snap.seq, cam, img, snap.arms_in_pictures, openings)
            if out:
                return out
        return views_of(snap, self._openings(snap))

    def _held_region(self, arm: str, view: View) -> np.ndarray:
        """What the gripper holds, in its own wrist camera's picture (see HELD_MAX_SHARE)."""
        from nativerua.robot.control.chain import slide

        w, h = view.camera.width, view.camera.height
        reading = view.arms.get(arm)
        if reading is None:
            return np.zeros((h, w), bool)
        best, how = None, "fingers"
        px = view.camera.pixel(slide(reading.flange, self.rig.grasp_reach)[:3, 3])
        if px is not None:
            xi, yi = min(max(int(round(px[0])), 0), w - 1), min(max(int(round(px[1])), 0), h - 1)
            try:
                segments = self.segment(view, points=[px])
            except Refused:
                segments = []
            for seg in segments:
                if seg.mask[yi, xi] and np.count_nonzero(seg.mask) <= HELD_MAX_SHARE * seg.mask.size \
                        and (best is None or seg.score > best[1]):
                    best = (seg.mask, float(seg.score))
        if best is not None:
            region, how = best[0].astype(np.uint8), "seg"
        else:
            region = np.zeros((h, w), np.uint8)
            ys, xs = np.nonzero(view.fingers(arm))
            if len(xs) >= 3:
                cv2.fillConvexPoly(region, cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32)), 1)
        if HELD_PAD_PX:
            region = cv2.dilate(region, np.ones((2 * HELD_PAD_PX + 1,) * 2, np.uint8))
        region = region > 0
        self.log({"kind": "held", "cam": view.cam, "by": how, "share": round(float(region.mean()), 3)})
        return region

    def view(self, cam: str) -> View:
        view = self.views().get(cam)
        if view is None:
            raise Refused(f"no {cam} picture in the latest observation")
        return view

    def _openings(self, snap: Snapshot) -> dict[str, float] | None:
        """Finger openings for squeezing grippers (their readings lag the fingers)."""
        driver = getattr(self.host, "driver", None)
        if driver is None:
            return None
        arms = snap.arms_in_pictures
        out = {arm: min(1.0, float(arms[arm].gripper) + SQUEEZE_LAG) for arm in ARMS if driver.squeezing(arm)}
        return out or None

    # -- outlines ----------------------------------------------------------------------------------
    def segment(self, view: View, **prompt) -> list:
        t0 = time.monotonic()
        if prompt.get("points"):
            # a pixel may lie up to half a pixel past the edge centres; segmenter takes only 0..size-1
            w, h = view.camera.width - 1, view.camera.height - 1
            prompt["points"] = [(min(max(float(x), 0.0), w), min(max(float(y), 0.0), h))
                                for x, y in prompt["points"]]
        try:
            if getattr(self.sam, "accepts_view", False):
                found = self.sam.segment(view.image, view=view, **prompt)
            else:
                found = self.sam.segment(view.image, **prompt)
        except SegmentationUnavailable as exc:
            raise Refused(f"the segmenter service is not answering right now ({exc}); try again in a moment") from None
        except SegmentationError as exc:
            raise Refused(f"segmenter refused the request: {exc}") from None
        top = sorted(found, key=lambda s: -s.score)[:LOG_TOP]
        self.log({"kind": "seg", "cam": view.cam, "prompt": {k: v for k, v in prompt.items() if v is not None},
                  "found": len(found), "s": round(time.monotonic() - t0, 3),
                  "top": [[round(float(s.score), 3), [int(v) for v in s.box], int(s.area)] for s in top]})
        return found

    def _segment_each(self, views: list[View], **prompt) -> dict[str, list]:
        """The same prompt in several pictures at once."""
        jobs = {v.cam: self._pool.submit(self.segment, v, **prompt) for v in views}
        return {cam: job.result() for cam, job in jobs.items()}

    def register(self, view: View, pixels: np.ndarray, label: str, score: float, prompt: dict) -> Mask:
        area = int(np.count_nonzero(pixels))
        ys, xs = np.nonzero(pixels)
        share = float(np.count_nonzero(pixels & view.robot)) / max(area, 1)
        mask = Mask(id=self.next_mask, cam=view.cam, label=label, score=round(float(score), 3), pixels=pixels,
                    box=_box_of(pixels), centroid=(round(float(xs.mean()), 1), round(float(ys.mean()), 1)),
                    area=area, seq=view.seq, robot_share=round(share, 3), prompt=prompt)
        self.next_mask += 1
        self.masks[mask.id] = (mask, view)
        while len(self.masks) > KEEP_MASKS:
            self.masks.popitem(last=False)
        return mask

    def find(self, cam: str, text=None, *, at=None, points=None, labels=None, box=None) -> MaskList:
        prompt, label = _prompt(text, at, points, labels, box)
        view = self.view(cam)
        found = self.segment(view, **prompt)
        if "text" in prompt:
            found = [s for s in found if s.score >= TEXT_MIN_SCORE]
        kept: list = []
        for seg in sorted(found, key=lambda s: -s.score):
            if seg.area < MIN_PIXELS or any(iou(seg.mask, k.mask) > SAME_OUTLINE_IOU for k in kept):
                continue
            kept.append(seg)
        if "text" in prompt:
            kept = kept[:TEXT_MAX]
        shown = {k: v for k, v in prompt.items() if v is not None}
        return MaskList(self.register(view, seg.mask.astype(bool), label, seg.score, shown) for seg in kept)

    def mask_and_view(self, mask: Mask) -> tuple[Mask, View]:
        """The registered outline behind a Mask from a cell, with the cell's pixels if they still fit."""
        entry = self.masks.get(getattr(mask, "id", None))
        if entry is None:
            raise Refused(f"Mask#{getattr(mask, 'id', '?')} is not known (too old, or not from find)")
        known, view = entry
        pixels = getattr(mask, "pixels", None)
        if (isinstance(pixels, np.ndarray) and pixels.shape == known.pixels.shape and pixels.dtype == bool
                and pixels.any() and not np.array_equal(pixels, known.pixels)):
            known = Mask(**{**known.__dict__, "pixels": pixels, "area": int(np.count_nonzero(pixels)),
                            "box": _box_of(pixels)})
        return known, view

    # -- measuring ---------------------------------------------------------------------------------
    def measure(self, target, *, cams="auto") -> Thing:
        allowed = _cams(cams)
        t0 = time.monotonic()
        if isinstance(target, Thing):
            thing = self._again(target, allowed)
        else:
            start = self._target(target, allowed)
            thing = start if isinstance(start, Thing) else self._measure(start, allowed)[0]
        self.log({"kind": "measure", "target": _describe(target), "id": thing.id, "found": thing.found,
                  "views": thing.views, "center": thing.center_xyz, "size": thing.size, "warning": thing.warning,
                  "s": round(time.monotonic() - t0, 3)})
        return thing

    def things(self) -> list[Thing]:
        return [self.records[i].thing for i in sorted(self.records)]

    # -- what the hands carry ----------------------------------------------------------------------
    def grasped(self, tcp, hand: str, thing: int | None = None) -> None:
        """A close of ``hand`` caught something at grasp pose ``tcp``: the measured object it caught (see
        CARRY_GAP; ``thing``: the motion driver's pick) moves with the hand till :meth:`released`, so that
        measuring it again looks where the hand has it, or set it down."""
        tcp = np.asarray(tcp, float)
        self.released(tcp, hand)
        best = None
        for thing_id, rec in self.records.items():
            near = _reaching(tcp[:3, 3], self._solid_now(thing_id, rec).mean(axis=0), rec.thing.size)
            if near is not None and (best is None or (thing_id != thing, near) < best[0]):
                best = ((thing_id != thing, near), thing_id)
        if best is None:
            return
        caught = best[1]
        for arm, held in self.carried.items():
            if arm != hand and caught in held:  # taken from the other hand: where that hand has it now
                self._set_down(caught, self._grasp_pose(arm) @ np.linalg.inv(held.pop(caught)))
        self.carried[hand][caught] = tcp.copy()
        self.log({"kind": "carry", "arm": hand, "held": [caught], "pick": thing})

    def released(self, tcp, hand: str) -> None:
        """``hand`` let go at grasp pose ``tcp`` (or what it held slipped out there): what it carried is
        taken to be where the hand brought it."""
        held = self.carried.get(hand)
        if not held:
            return
        tcp = np.asarray(tcp, float)
        for thing_id, grasp in held.items():
            self._set_down(thing_id, tcp @ np.linalg.inv(grasp))
        self.log({"kind": "carry", "arm": hand, "set": sorted(held)})
        self.carried[hand] = {}

    def _set_down(self, thing_id: int, move: np.ndarray) -> None:
        """Its record moved as the hand moved (``move``) between taking it and letting go."""
        rec = self.records.get(thing_id)
        if rec is None:
            return
        rec.solid = rec.solid @ move[:3, :3].T + move[:3, 3]
        rec.bottom = float(rec.solid[:, 2].min())
        rec.yaw = float(rec.yaw + math.degrees(math.atan2(move[1, 0], move[0, 0])))
        rec.held_by = None
        rec.set_down = True

    def _carrier(self, thing_id: int) -> str | None:
        """The hand that carries the object, while it holds something."""
        return next((arm for arm, held in self.carried.items() if thing_id in held and self._holding(arm)), None)

    def _solid_now(self, thing_id: int, rec: _Record) -> np.ndarray:
        """A remembered object's solid where it is taken to be now: as measured, or set down, or moved
        with the hand that carries it."""
        arm = self._carrier(thing_id)
        if arm is None:
            return rec.solid
        move = self._grasp_pose(arm) @ np.linalg.inv(self.carried[arm][thing_id])
        return rec.solid @ move[:3, :3].T + move[:3, 3]

    def _target(self, target, allowed: list[str]):
        if isinstance(target, str):
            return self._by_words(target, allowed)
        if isinstance(target, Mask):
            mask, view = self.mask_and_view(target)
            return _Target(mask, view, mask.label, text=mask.prompt.get("text"), click=_clicked(mask.prompt))
        if isinstance(target, (tuple, list)) and len(target) == 2 and isinstance(target[0], str):
            return self._by_pixel(check_cam(target[0]), target[1])
        if isinstance(target, (tuple, list)) and target and all(isinstance(m, Mask) for m in target):
            pairs = [self.mask_and_view(m) for m in target]
            cams = [m.cam for m, _ in pairs]
            if len(set(cams)) != len(cams):
                raise Refused("measure: give at most one Mask per camera (all of the same object)")
            first, view = pairs[0]
            return _Target(first, view, first.label, text=first.prompt.get("text"), given=pairs[1:],
                           click=_clicked(first.prompt))
        raise Refused("measure: target is words ('red cup'), a Mask, (cam, (x, y)), a list of Masks of one "
                      "object in different cameras, or a Thing measured before")

    def _by_words(self, text: str, allowed: list[str], near: np.ndarray | None = None, me: int | None = None):
        text = text.strip()
        if not text:
            raise Refused("measure: the words name the object, e.g. 'red cup'")
        views = self.views()
        present = [views[c] for c in allowed if c in views]
        if not present:
            raise Refused("no pictures from those cameras in the latest observation")
        answers = self._segment_each(present, text=text, min_score=CANDIDATE_MIN_SCORE, max_masks=TEXT_MAX)
        instances = {v.cam: self._instances(v, answers[v.cam]) for v in present}
        cams = [v.cam for v in present if instances[v.cam]]
        if not cams:
            candidates = []
            for v in present:
                for seg in sorted(answers[v.cam], key=lambda s: -s.score)[:2]:
                    m = parts(seg.mask)
                    if np.count_nonzero(m) >= MIN_PIXELS:
                        mask = self.register(v, m, text, seg.score, {"text": text})
                        candidates.append(f"Mask#{mask.id} {v.cam} score {mask.score:.2f} at "
                                          f"({mask.centroid[0]:.0f}, {mask.centroid[1]:.0f})")
            return Thing(id=0, label=text, found=False, candidates=candidates,
                         why_missing=f"no '{text}' outlined in {', '.join(v.cam for v in present)}"
                         + (" (only weak matches, listed below)" if candidates else ""),
                         notes=["the words find by appearance: name how it looks (colour, shape), or point "
                                "at it with robot.find(cam, at=(x, y))"])
        # the head sees the whole table: start there when it shows the object
        cam = cams[0] if cams[0] == "head" else max(cams, key=lambda c: instances[c][0][1])
        view = views[cam]
        masks = [self.register(view, m, text, s, {"text": text}) for m, s in instances[cam]]
        pick = 0
        if near is not None:
            px = view.camera.pixel(near)
            if px is not None:
                # the nearest that does not show where another remembered Thing is
                order = sorted(range(len(masks)),
                               key=lambda i: math.hypot(masks[i].centroid[0] - px[0], masks[i].centroid[1] - px[1]))
                claims = {i: self._claimed(view, masks[i], me) for i in order}
                free = [i for i in order if claims[i] is None]
                if not free:
                    taken = ", ".join(f"Mask#{masks[i].id} (Thing#{claims[i]})" for i in order[:OTHER_MAX])
                    more = f" and {len(order) - OTHER_MAX} more" if len(order) > OTHER_MAX else ""
                    return Thing(id=0, label=text, found=False,
                                 why_missing=f"each '{text}' outlined in {cam} is where another Thing is: {taken}{more}",
                                 notes=["measure one of those Masks if it is the one you mean"])
                pick = free[0]
        chosen = masks[pick]
        notes = []
        floor = min(OTHER_SCORE, OTHER_SHARE * chosen.score)
        others = [m for m in masks if m is not chosen and m.score >= floor]
        if others:
            listed = ", ".join(f"Mask#{m.id} at ({m.centroid[0]:.0f}, {m.centroid[1]:.0f}) score {m.score:.2f}"
                               for m in others[:OTHER_MAX])
            more = f" and {len(others) - OTHER_MAX} more" if len(others) > OTHER_MAX else ""
            notes.append(f"measured Mask#{chosen.id} (score {chosen.score:.2f}); other '{text}' in {cam}: {listed}{more}"
                         " - measure one of those Masks if it is the one you mean")
        return _Target(chosen, view, text, text=text, text_found={c: answers[c] for c in answers if c != cam},
                       notes=notes)

    def _instances(self, view: View, segments) -> list[tuple[np.ndarray, float]]:
        """Distinct outlines worth measuring among the segmenter's answer to words, best first."""
        kept: list[tuple[np.ndarray, float]] = []
        for seg in sorted(segments, key=lambda s: -s.score):
            if seg.score < TEXT_MIN_SCORE:
                continue
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size:
                continue
            if any(iou(m, k) > SAME_OUTLINE_IOU for k, _ in kept):
                continue
            if np.count_nonzero(m & view.robot) >= ON_ROBOT * area and seg.score < ROBOT_SCORE:
                continue
            kept.append((m, float(seg.score)))
        return kept[:TEXT_MAX]

    def _by_pixel(self, cam: str, xy):
        view = self.view(cam)
        x, y = pixel_of(xy, view.camera)
        xi, yi = int(round(x)), int(round(y))
        best = None
        for seg in self.segment(view, points=[(x, y)]):
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size or not seg.mask[yi, xi]:
                continue
            if best is None or seg.score > best[1]:
                best = (m, float(seg.score))
        if best is None:
            return Thing(id=0, label=f"at ({x:.0f}, {y:.0f})", found=False,
                         why_missing=self._covered(view, (x, y)) or f"segmenter outlines no object at ({x:.0f}, {y:.0f}) "
                         f"in {cam} (only the table, or nothing)")
        mask = self.register(view, best[0], f"at ({x:.0f}, {y:.0f})", best[1], {"points": [(x, y)], "labels": [1]})
        return _Target(mask, view, mask.label, click=(x, y))

    def _measure(self, target: _Target, allowed: list[str], *, prior: _Record | None = None,
                 remember: bool = True) -> tuple[Thing, hull.Shape | None, list[hull.Sight]]:
        view = target.view
        first_mask = parts(target.mask.pixels)
        area = int(np.count_nonzero(first_mask))
        if area < MIN_PIXELS:
            return self._missing(target, prior, f"Mask#{target.mask.id} is too small to measure"), None, []
        if view.held is not None and np.count_nonzero(first_mask & view.held) >= ON_ROBOT * area:
            arm = view.cam.removesuffix("_wrist")
            return self._missing(target, prior, f"Mask#{target.mask.id} shows what the {arm} gripper holds, too close "
                                 "to its own wrist camera to measure: measure it in the head camera, or work out "
                                 "where it is from the gripper", covered=False), None, []
        if np.count_nonzero(first_mask & view.robot) >= ON_ROBOT * area and target.mask.score < ROBOT_SCORE:
            return self._missing(target, prior, f"Mask#{target.mask.id} lies on the robot's own arm or gripper"), \
                None, []
        table = (self.rig.table_x, self.rig.table_y)
        first = hull.Sight(view.cam, view.camera, first_mask, view.blind, table)
        colour = colour_of(view.lab, first_mask, view.blind)
        used: dict[str, tuple[Mask, hull.Sight]] = {view.cam: (target.mask, first)}
        notes = list(target.notes)
        if view.seq != self.host.snap.seq:
            notes.append(f"Mask#{target.mask.id} is from an earlier picture: if the object moved since, find it again")
        if target.given is not None:
            for m, v in target.given:
                used[m.cam] = (m, hull.Sight(v.cam, v.camera, parts(m.pixels), v.blind, table))
        else:
            views = self.views()
            matcher = Matcher(self.segment, first, colour, text=target.text, floor=self.rig.table_z,
                              text_min_score=CANDIDATE_MIN_SCORE)
            for cam in allowed:
                other = views.get(cam)
                if cam in used or other is None:
                    continue
                cand = matcher.find_in(other, text_found=target.text_found.get(cam), clicks=target.clicks)
                if cand is not None:
                    m = self.register(other, cand.mask, target.label, cand.score,
                                      {"same as": f"Mask#{target.mask.id}", "by": cand.how})
                    used[cam] = (m, hull.Sight(cam, other.camera, cand.mask, other.blind, table))
        sights = [s for _, s in used.values()]
        height = prior.height if prior is not None else None
        floor = self.rig.table_z
        if prior is not None and prior.held_by is None and not prior.set_down and prior.height is not None \
                and target.clicks:
            floor = prior.bottom  # found where it was: still on the same support
        shape, sights = self._solve(sights, height, floor, notes)
        if not shape.ok:
            why = shape.notes[-1] if shape.notes else "no solid fits the outlines"
            return self._missing(target, prior, why), shape, sights
        thing = self._thing(target, shape, sights, {s.cam: used[s.cam][0] for s in sights}, colour, prior, notes,
                            remember=remember, floor=floor, height_known=height is not None)
        return thing, shape, sights

    def _solve(self, sights: list[hull.Sight], height: float | None, floor: float,
               notes: list[str]) -> tuple[hull.Shape, list[hull.Sight]]:
        if len(sights) >= 2:
            shape = hull.shape(sights, self.rig.table_z)
            while shape.ok and len(sights) >= 3:
                worst = min(sights[1:], key=lambda s: shape.explained.get(s.cam, 0.0))
                if shape.explained.get(worst.cam, 0.0) >= DISAGREE:
                    break
                notes.append(f"left out the {worst.cam} outline: it does not fit the others")
                sights = [s for s in sights if s is not worst]
                shape = hull.shape(sights, self.rig.table_z)
            if not shape.ok and len(sights) >= 2:
                from nativerua.robot.perception.rgb.triangulation import triangulate_shape
                sh_tri = triangulate_shape(sights, self.rig.table_z, max_reprojection_error_px=6.5)
                if sh_tri.ok and (self.rig.table_z - 0.12 <= sh_tri.center[2] <= self.rig.table_z + 0.55):
                    return sh_tri, sights
            if shape.ok:
                return shape, sights
            notes.append(f"the {', '.join(s.cam for s in sights[1:])} outline does not fit the {sights[0].cam} one: "
                         f"measured from {sights[0].cam} alone")
            sights = sights[:1]
        return hull.single(sights[0], floor, height=height), sights

    def _thing(self, target: _Target, shape: hull.Shape, sights: list[hull.Sight], masks: dict[str, Mask], colour,
               prior: _Record | None, notes: list[str], *, remember: bool, floor: float, height_known: bool) -> Thing:
        snap = self.host.snap
        center = tuple(round(float(v), 4) for v in shape.center)
        size = tuple(round(float(v), 4) for v in shape.size)
        top = round(float(shape.top), 4)
        rec = prior
        if rec is None:
            rec = self._identify(target.view, masks[target.view.cam].pixels, colour)
        thing_id = rec.thing.id if rec is not None else 0
        on, on_z, held_by = self._support(shape, thing_id)
        warnings = []
        hull_notes = [n for n in shape.notes if not n.startswith(("seen by one camera", "seen only from above"))]
        advised = False
        if shape.single:
            cam = shape.views[0]
            above = any(n.startswith("seen only from above") for n in shape.notes)
            height = "unknown" if above else "guessed"
            blocker = self._hiding_from_head(center) if cam != "head" else None
            advised = not height_known
            if height_known:
                warnings.append(f"1 view ({cam}): height from its earlier measurement")
            elif blocker is not None:
                warnings.append(f"1 view ({cam}{', from above' if above else ''}): height {height} - the {blocker} "
                                f"arm hides it from the head camera; {self._hover_advice(shape, held_by)}")
            elif above:
                warnings.append(f"1 view ({cam}, looking straight down on it): height unknown - "
                                f"{self._hover_advice(shape, held_by)}")
            else:
                warnings.append(f"1 view ({cam}): height guessed - {self._hover_advice(shape, held_by)}")
        else:
            worst = min(shape.explained.get(c, 0.0) for c in shape.views)
            if worst < DISAGREE:
                warnings.append(f"the cameras agree only roughly ({100 * worst:.0f}% of an outline explained): "
                                "check with robot.look('all', masks=[thing], tile=True)")
            standing = self._standing_instead(shape, sights, floor) if held_by is None else None
            if standing is not None:
                others = [s.cam for s in sights[1:]]
                warnings.append(f"the {' and '.join(others)} camera{'s see' if len(others) > 1 else ' sees'} only "
                                f"part of it: it may stand {1000 * standing.size[2]:.0f} mm tall at "
                                f"({standing.center[0]:.3f}, {standing.center[1]:.3f}), as the {sights[0].cam} "
                                f"picture alone suggests, not lie low - {self._hover_advice(standing, held_by)}")
                advised = True
        if held_by is not None:
            warnings.insert(0, f"held by {held_by}: the fingers hide part of it")
        else:
            hidden, more = self._hidden(sights, shape, advised=advised)
            warnings += hidden
            notes += more
        warning = "; ".join(warnings) or None
        if shape.kind == "hangs":
            hull_notes = [n for n in hull_notes if not n.startswith("widest at the top")]
            if shape.size[2] >= HANG_NOTE_MIN:
                notes.append("widest at the top (a bowl or cup, or a tall can or bottle): top is its rim, size the "
                             "rim's; the top can read high, not low - of several alike, the lowest top is closest")
        notes.extend(hull_notes)
        if prior is not None and prior.thing.found and prior.thing.center_xyz is not None:
            moved = math.dist(center[:2], prior.thing.center_xyz[:2])
            if moved > MOVED and prior.height is not None:
                notes.append(f"moved {100 * moved:.1f} cm since it was last measured")
            elif moved > MOVED:
                notes.append(f"{100 * moved:.1f} cm from where the earlier one-camera measurement put it")
        if not remember:
            return Thing(id=thing_id, label=target.label, found=True, center_xyz=center, top=top, size=size,
                         grip_yaw=None if shape.round else round(float(shape.grip_yaw), 1), on=on, on_z=on_z,
                         views=list(shape.views), err_mm=_round_err(shape.err_mm), warning=warning, masks=masks,
                         seq=snap.seq, round=shape.round, notes=notes, step=snap.step)
        if thing_id == 0:
            thing_id = self.next_thing
            self.next_thing += 1
        label = target.label
        if rec is not None and target.text is None and rec.text is not None:
            label = rec.thing.label  # keep the words over a pixel label
        thing = Thing(id=thing_id, label=label, found=True, center_xyz=center, top=top, size=size,
                      grip_yaw=None if shape.round else round(float(shape.grip_yaw), 1), on=on, on_z=on_z,
                      views=list(shape.views), err_mm=_round_err(shape.err_mm), warning=warning, masks=masks,
                      seq=snap.seq, round=shape.round, notes=notes, step=snap.step)
        bottom = float(shape.bottom)
        if not shape.single:
            height = float(shape.top - shape.bottom)
        elif height_known and prior is not None:
            height = prior.height
        else:
            height = None
        text = target.text or (rec.text if rec is not None else None)
        self.records[thing_id] = _Record(thing=thing, text=text,
                                         solid=solid_points(center, size, shape.yaw, shape.round, bottom, top),
                                         bottom=bottom, height=height, colour=colour, yaw=float(shape.yaw or 0.0),
                                         held_by=held_by)
        # measured in a hand, or about where the hand that carries it has it: it goes on with that hand from
        # here; measured anywhere else, no hand carries it
        for arm, held in self.carried.items():
            if arm == held_by or (held_by is None and thing_id in held and self._holding(arm)
                                  and _reaching(self._grasp_pose(arm)[:3, 3], center, size) is not None):
                held[thing_id] = self._grasp_pose(arm)
            else:
                held.pop(thing_id, None)
        return thing

    @staticmethod
    def _standing_instead(shape: hull.Shape, sights: list[hull.Sight], floor: float) -> hull.Shape | None:
        """The first camera's own reading of an object the other cameras see only part of, when that
        reads it standing much taller than the box lying low and long down its view (see CONFIRMED_MIN)."""
        first = sights[0]
        if len(sights) < 2 or not first.whole or any(s.whole for s in sights[1:]):
            return None
        if shape.confirmed.get(first.cam, 1.0) >= CONFIRMED_MIN:
            return None
        down = np.asarray(shape.center[:2], float) - first.camera.position[:2]
        length, width = float(shape.size[0]), float(shape.size[1])
        if shape.round or np.linalg.norm(down) < 1e-6:
            return None
        phi = math.radians(shape.yaw or 0.0) - math.atan2(down[1], down[0])
        along = length * abs(math.cos(phi)) + width * abs(math.sin(phi))
        across = length * abs(math.sin(phi)) + width * abs(math.cos(phi))
        if along < LONG_ALONG * across:
            return None
        one = hull.single(first, floor)
        tall = float(shape.size[2])
        if not one.ok or one.size[2] < max(TALLER_RATIO * tall, tall + TALLER_BY):
            return None
        return one

    def _missing(self, target: _Target, prior: _Record | None, why: str, *, covered: bool = True) -> Thing:
        if covered and target.click is not None:
            why = self._covered(target.view, target.click) or why
        elif covered and target.place is not None:
            views = self.views()
            hidden = self._arm_over([views[c] for c in ORDER if c in views], target.place)
            if hidden is not None:
                why = f"{why} - {hidden}: move the arm aside and measure again"
        return Thing(id=prior.thing.id if prior is not None else 0, label=target.label, found=False,
                     why_missing=why, notes=list(target.notes), masks={target.view.cam: target.mask},
                     seq=self.host.snap.seq, step=self.host.snap.step)

    @staticmethod
    def _covered(view: View, xy) -> str | None:
        """Why an object clicked at this pixel is not measured, when the robot covers the pixel in the
        picture (see ON_ROBOT_PATCH): which arm, and what to do."""
        labels = view.labels()
        h, w = labels.shape
        x, y = min(max(int(round(xy[0])), 0), w - 1), min(max(int(round(xy[1])), 0), h - 1)
        value = int(labels[y, x])
        if value == 0:
            patch = labels[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
            if np.count_nonzero(patch) <= ON_ROBOT_PATCH * patch.size:
                return None
            values, counts = np.unique(patch[patch > 0], return_counts=True)
            value = int(values[np.argmax(counts)])
        arm = view.arm_of(value)
        said = _covering(arm, view.cam, f"({xy[0]:.0f}, {xy[1]:.0f})")
        if view.cam == f"{arm}_wrist":
            return f"{said}: measure it in another camera's picture"
        return f"{said}: move the arm aside and measure again, or measure it in another camera's picture"

    def _identify(self, view: View, pixels: np.ndarray, colour) -> _Record | None:
        """The remembered object this outline shows, if any."""
        best = None
        for thing_id, rec in self.records.items():
            region, share = silhouette(view.camera, self._solid_now(thing_id, rec))
            if region is None or share < 0.5:
                continue
            overlap = iou(region, pixels)
            if overlap < SAME_THING_IOU:
                continue
            gap = colour_gap(rec.colour, colour)
            if math.isfinite(gap) and gap > SAME_THING_COLOUR:
                continue
            if best is None or overlap > best[0]:
                best = (overlap, rec)
        return best[1] if best is not None else None

    def _claimed(self, view: View, mask: Mask, me: int | None) -> int | None:
        """The number of another remembered Thing this outline shows (where it is now), if any."""
        pixels = parts(mask.pixels)
        rec = self._identify(view, pixels, colour_of(view.lab, pixels, view.blind))
        return rec.thing.id if rec is not None and rec.thing.id != me else None

    def _grasp_pose(self, arm: str) -> np.ndarray:
        from nativerua.robot.control.chain import slide

        return slide(self.host.snap.arms[arm].flange, self.rig.grasp_reach)

    def _holding(self, arm: str) -> bool:
        driver = getattr(self.host, "driver", None)
        return bool(driver is not None and driver.holding(arm))

    def _support(self, shape: hull.Shape, me: int) -> tuple[str, float | None, str | None]:
        """What the object rests on: (on, on_z, arm holding it)."""
        for arm in self.rig.arms:
            if self._holding(arm):
                grip = self._grasp_pose(arm)[:3, 3]
                if _box_gap(grip, shape.center, shape.size, shape.yaw) <= HELD_GAP:
                    return f"held by {arm}", None, arm
        bottom = float(shape.bottom)
        if bottom <= self.rig.table_z + ON_TABLE:
            return "table", self.rig.table_z, None
        best = None
        for rec in self.records.values():
            t = rec.thing
            if t.id == me or not t.found or t.top is None or rec.held_by is not None or rec.set_down \
                    or any(t.id in held for held in self.carried.values()):
                continue  # (not where it was measured)
            if abs(t.top - bottom) > STACK_GAP:
                continue
            gap = _box_gap((shape.center[0], shape.center[1], t.top - 0.5 * t.size[2]),
                           t.center_xyz, t.size, rec.yaw)
            if gap > 0.01:
                continue
            if best is None or abs(t.top - bottom) < abs(best.top - bottom):
                best = t
        if best is not None:
            return f"Thing#{best.id}", best.top, None
        return f"something at z {bottom:.3f}", round(bottom, 4), None

    def _hover_advice(self, shape: hull.Shape, held_by: str | None) -> str:
        busy = {arm for arm in ARMS if self._holding(arm)} | ({held_by} if held_by else set())
        got = self._look_pose(shape, busy)
        if got is None:
            alt = self._look_pose(shape, set()) if busy else None
            if alt is not None and alt[0] in busy:
                return (f"only the {alt[0]} wrist camera could look down on it, and what the {alt[0]} gripper holds "
                        "would hide it: take its size as rough, or put that down first")
            return "no wrist camera can look down on it from close by: take its size as rough"
        arm, point, _, clear = got[:4]
        text = (f"for a position within a few mm, look down on it with a wrist camera: robot.goto('{arm}', ({point[0]:.3f}, {point[1]:.3f}, "
                f"{point[2]:.3f}), {self._look_angles(got)}), then measure this Thing again")
        worst = min(clear, key=clear.get) if clear else None  # (empty: not checked)
        if worst is not None and clear[worst] < LOOK_CLEAR:
            text += f" (the robot will still hide about {100 * (1 - clear[worst]):.0f}% of it in {worst})"
        return text

    def _look_angles(self, got) -> str:
        """The hand's angles at a pose from :meth:`_look_pose`, as goto's keywords."""
        return f"pitch={got[2]}, yaw=0"

    def _look_pose(self, shape: hull.Shape, busy: set[str]):
        """(arm, grasp point, pitch, {camera: share of the object left free}) of the best pose for a wrist
        camera to look down on an object (see HOVER_ABOVE), or None when no arm reaches any."""
        snap = getattr(self.host, "snap", None)
        if snap is None or not shape.ok or shape.size is None or shape.top is None:
            return None
        views = self.views()
        head = views.get("head")
        openings = head.openings if head is not None else None
        bottom = shape.bottom if shape.bottom is not None else shape.top - shape.size[2]
        corners = solid_points(shape.center, shape.size, shape.yaw, shape.round, bottom, shape.top)
        target = np.array([shape.center[0], shape.center[1], shape.top])
        near = "left" if shape.center[0] < 0 else "right"
        arms = [a for a in (near, "right" if near == "left" else "left") if a not in busy] or [near]
        # the camera's distance to the top: the one the best pose (over it, pitch 60) gives, or for a big
        # object first the one from which it fills HOVER_SHARE of the picture
        above = max(HOVER_MIN_Z, shape.top + HOVER_ABOVE)
        lens, _ = _wrist_offset(60)
        close = above + lens[2] - shape.top
        fits = WRIST_FOCAL * math.sqrt(float(shape.size[0] * shape.size[1]) / (HOVER_SHARE * WIDTH * HEIGHT))
        best = None
        for distance in ([fits] if fits > close else []) + [close]:
            for pitch in LOOK_PITCHES:
                lens, axis = _wrist_offset(pitch)
                centred = target - distance * axis - lens
                back = GRASP_REACH * rotation_of(pitch, 0.0, 0.0)[:, 0]
                for aside in (0.0, LOOK_ASIDE):
                    for arm in arms:
                        point = centred + np.array([-aside if arm == "left" else aside, 0.0, 0.0])
                        if np.linalg.norm(point - back - np.asarray(ARM_BASES[arm][0])) > ARM_SPAN:
                            continue
                        if arm not in self._chains:
                            self._chains[arm] = arm_chain(arm)
                        chain = self._chains[arm]
                        sol, _ = ik.solve(chain, homogeneous(rotation_of(pitch, 0.0, 0.0), point),
                                          snap.arms[arm].joints)
                        if not (sol.reached and sol.clear):
                            continue
                        there = dict(snap.arms)
                        flange = chain.flange(sol.q)
                        there[arm] = ArmReading(joints=sol.q, flange=flange, gripper=snap.arms[arm].gripper)
                        cams = [Camera(f"{arm}_wrist", WRIST_FOCAL, wrist_pose(flange))]
                        if head is not None:
                            cams.append(head.camera)
                        clear = {cam.name: _free_share(cam, corners, robot_mask(cam, there, openings))
                                 for cam in cams}
                        if min(clear.values()) >= LOOK_CLEAR:
                            return arm, point, pitch, clear
                        if best is None or min(clear.values()) > min(best[3].values()):
                            best = (arm, point, pitch, clear)
            if best is not None:
                return best  # from closer the object would fill too much of the picture
        return best

    def _arm_hiding(self, view: View, points: np.ndarray) -> str | None:
        """The arm whose picture covers most of these points' pixels in a view, if any."""
        px, depth = view.camera.project(points)
        ok = (depth > 0.02) & (px[:, 0] >= 0) & (px[:, 0] <= view.camera.width - 1) & (px[:, 1] >= 0) \
            & (px[:, 1] <= view.camera.height - 1)
        if not ok.any():
            return None
        xi, yi = np.round(px[ok, 0]).astype(int), np.round(px[ok, 1]).astype(int)
        best = None
        for arm in self.rig.arms:
            if arm not in view.arms:
                continue
            m = view.arm_mask(arm)
            if view.held is not None and view.cam == f"{arm}_wrist":
                m = m | view.held  # with what it holds
            share = float(m[yi, xi].mean())
            if share >= 0.3 and (best is None or share > best[1]):
                best = (arm, share)
        return best[0] if best else None

    def _hiding_from_head(self, center) -> str | None:
        """The arm that hides this point from the head camera, if one does."""
        head = self.views().get("head")
        if head is None:
            return None
        c = np.asarray(center, float)
        ring = np.array([c + [dx, dy, 0.0] for dx in (-0.01, 0.0, 0.01) for dy in (-0.01, 0.0, 0.01)])
        return self._arm_hiding(head, ring)

    def _hidden(self, sights: list[hull.Sight], shape: hull.Shape, *, advised: bool) -> tuple[list[str], list[str]]:
        """(warnings, notes) about sides of the object that no camera sees past.  advised: the
        warnings already say where to look from."""
        views = self.views()
        sides: dict[str, tuple[float, list[str], list[str]]] = {}  # side -> (reach, reasons, arms)
        for h in hull.hidden_reach(sights, shape):
            if h.reach < HIDDEN_NOTE:
                continue
            reasons, arms = [], []
            for cam, why in h.why.items():
                if why == "robot":
                    view = views.get(cam)
                    arm = self._arm_hiding(view, h.points) if view is not None else None
                    reasons.append(f"behind the {arm + ' arm' if arm else 'robot'} in {cam}")
                    arms += [arm] if arm else []
                elif why == "edge":
                    reasons.append(f"outside the {cam} picture")
            if not reasons:
                continue
            side = _side(h.normal)  # a round object's eight directions share four names
            reach, why0, arms0 = sides.get(side, (0.0, [], []))
            sides[side] = (max(reach, h.reach), list(dict.fromkeys(why0 + reasons)),
                           list(dict.fromkeys(arms0 + arms)))
        ranked = sorted(sides.items(), key=lambda kv: -kv[1][0])
        notes = [f"may reach up to {1000 * reach:.0f} mm further on its {side} side ({', '.join(why)})"
                 for side, (reach, why, _) in ranked if reach < HIDDEN_WARN]
        warned = [(side, entry) for side, entry in ranked if entry[0] >= HIDDEN_WARN]
        if not warned:
            return [], notes
        reach_text = " and ".join(f"{1000 * reach:.0f} mm further on its {side} side ({', '.join(why)})"
                                  for side, (reach, why, _) in warned)
        arms = list(dict.fromkeys(arm for _, (_, _, those) in warned for arm in those))
        if arms:
            fix = f" - move the {' and '.join(arms)} arm{'s' if len(arms) > 1 else ''} out of the way"
        else:
            fix = "" if advised else f" - {self._hover_advice(shape, None)}"
        return [f"partly hidden: may reach up to {reach_text}; center and size may be off{fix}"], notes

    # -- measuring a remembered object again ---------------------------------------------------------
    def _again(self, thing: Thing, allowed: list[str]) -> Thing:
        rec = self.records.get(thing.id)
        if rec is None:
            raise Refused(f"Thing#{thing.id} is not one this episode measured: measure it from words, a Mask or a "
                          "pixel")
        views = self.views()
        held = self._carrier(thing.id) is not None
        points = self._solid_now(thing.id, rec)
        middle = points.mean(axis=0)
        present = [views[c] for c in allowed if c in views]
        place = None if held else points  # where an arm may cover it (a held one is in the fingers)
        text_found = self._segment_each(present, text=rec.text, min_score=CANDIDATE_MIN_SCORE,
                                        max_masks=TEXT_MAX) if rec.text else {}
        best: dict[str, tuple[float, np.ndarray, float]] = {}
        # A one-camera measurement's solid is a guess (its height above all), so its outline may
        # hardly overlap the object's: then an outline that covers it, in the remembered colour, will do.
        guessed = rec.height is None
        loose: dict[str, tuple[float, np.ndarray, float]] = {}
        for view in present:
            region, share = silhouette(view.camera, points)
            if region is None or share < 0.5:
                continue
            segments = list(text_found.get(view.cam, []))
            click = self._click_for(view, region, middle)
            if click is not None:
                segments += self.segment(view, points=[click])
            for seg in segments:
                m = parts(seg.mask)
                area = int(np.count_nonzero(m))
                if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size:
                    continue
                if view.held is not None and np.count_nonzero(m & view.held) >= ON_ROBOT * area:
                    continue  # what the gripper holds, over the remembered object
                overlap = iou(m, region)
                if overlap >= REFIND_IOU:
                    if view.cam not in best or overlap > best[view.cam][0]:
                        best[view.cam] = (overlap, m, float(seg.score))
                    continue
                if not guessed:
                    continue
                cover = np.count_nonzero(m & region) / max(1, min(area, int(np.count_nonzero(region))))
                gap = colour_gap(rec.colour, colour_of(view.lab, m, view.blind))
                if cover < REFIND_COVER or not math.isfinite(gap) or gap > SAME_THING_COLOUR:
                    continue
                rank = cover * float(seg.score)
                if view.cam not in loose or rank > loose[view.cam][0]:
                    loose[view.cam] = (rank, m, float(seg.score))
        label = rec.thing.label
        if not best and loose:
            best = loose
        if best:
            top_iou = max(b[0] for b in best.values())
            cam = next(c for c in ORDER if c in best)
            if best[cam][0] < top_iou - 0.15:
                cam = max(best, key=lambda c: best[c][0])
            view = views[cam]
            overlap, m, score = best[cam]
            mask = self.register(view, m, label, score, {"again": f"Thing#{thing.id}"})
            target = _Target(mask, view, label, text=rec.text,
                             text_found={c: a for c, a in text_found.items() if c != cam}, clicks=[middle],
                             place=place)
            return self._measure(target, allowed, prior=rec)[0]
        there = "where the hand set it down" if rec.set_down else "where it was last measured"
        if rec.text:
            start = self._by_words(rec.text, allowed, near=middle, me=thing.id)
            if isinstance(start, Thing):
                start.id = thing.id
                start.why_missing = f"not {there if rec.set_down else 'where it was'}, and {start.why_missing}"
                hidden = self._arm_over(present, place) if place is not None else None
                if hidden is not None:
                    start.why_missing += f" - {hidden}: move the arm aside and measure again"
                return start
            start.notes.insert(0, f"not found {there}: measured the '{rec.text}' nearest to there")
            return self._measure(start, allowed, prior=rec)[0]
        why = f"nothing is {there} (it moved?)"
        hidden = self._arm_over(present, place) if place is not None else None
        if hidden is not None:
            why += f" - {hidden}: move the arm aside and measure again, or find it again in the pictures"
        else:
            why += ": find it again in the pictures"
        return Thing(id=thing.id, label=label, found=False, why_missing=why,
                     seq=self.host.snap.seq, step=self.host.snap.step)

    @staticmethod
    def _arm_over(views: list[View], points: np.ndarray) -> str | None:
        """Which arm covers the place of these points in the first picture where one covers more than
        REFIND_HIDDEN of it (see there), said as 'the left arm covers that place in the head picture'."""
        for view in views:
            region, share = silhouette(view.camera, points)
            if region is None or share < 0.5 or not region.any():
                continue
            on = view.labels()[region]
            if np.count_nonzero(on) <= REFIND_HIDDEN * on.size:
                continue
            return _covering(view.arm_of(int(np.bincount(on[on > 0]).argmax())), view.cam, "that place")
        return None

    @staticmethod
    def _click_for(view: View, region: np.ndarray, middle: np.ndarray) -> tuple[float, float] | None:
        """A pixel to click at: the remembered middle, or the region's pixel nearest it off the robot (and
        off what the gripper holds)."""
        free = region & ~view.blind
        if not free.any():
            return None
        px = view.camera.pixel(middle)
        if px is not None:
            xi, yi = int(round(px[0])), int(round(px[1]))
            if 0 <= xi < view.camera.width and 0 <= yi < view.camera.height and free[yi, xi]:
                return float(xi), float(yi)
        ys, xs = np.nonzero(free)
        if px is None:
            cx, cy = xs.mean(), ys.mean()
        else:
            cx, cy = px
        i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        return float(xs[i]), float(ys[i])

    # -- the surface under a pixel -----------------------------------------------------------------
    def surface_spot(self, cam: str, xy) -> Spot:
        """The surface under a pixel: the table top where the picture shows bare table, else where the
        other pictures show the same patch of surface (exact on textured surfaces), else where the
        pixel's ray enters the object outlined there, else the table top.  When the last two both
        exist and differ, the spot says so and lists the other."""
        view = self.view(cam)
        camera = view.camera
        x, y = pixel_of(xy, camera)
        top = self.rig.table_z
        match = level_depth(self.views(), cam, (x, y), floor=top)
        if self._bare_table(view, (x, y)) and (match.point is None or match.point[2] <= top + RAISED):
            return on_plane(camera, (x, y), top, "the table top (bare table in the picture)", table_z=top,
                            area=self._area())
        on_object, why = self._spot_on_object(view, (x, y))
        if match.point is None:
            return on_object if on_object is not None else _on_table(camera, (x, y), why, top, self._area())
        dist = float(np.linalg.norm(match.point - camera.position))
        spot = Spot(tuple(round(float(v), 4) for v in match.point), cam, (x, y),
                    f"the same surface in {' and '.join(match.cams)}", mm_per_px=round(1000.0 * dist / camera.focal, 1))
        if on_object is not None:
            gap = float(np.linalg.norm(np.array(on_object.xyz) - match.point))
            if gap > SPOT_AGREE:
                spot.warning = (f"the outline there ({on_object.source}) puts the point {1000 * gap:.0f} mm away; "
                                "check with robot.look(marks=...)")
                spot.others.append(f"{on_object.source}: ({', '.join(f'{v:.3f}' for v in on_object.xyz)})")
            else:
                spot.source += f", on {on_object.source}"
        return spot

    def _area(self) -> tuple | None:
        """The table area, with a margin, that spots off it are warned of (None: RoboDojo's)."""
        return None

    def _bare_table(self, view: View, xy) -> bool:
        """Whether the pixel shows bare table top (see TABLE_WORDS)."""
        if view._table is None:
            try:
                found = self.segment(view, text=self.table_words, min_score=TABLE_MIN_SCORE, max_masks=8)
            except Refused:
                return False
            table = np.zeros((view.camera.height, view.camera.width), bool)
            for seg in found:
                table |= np.asarray(seg.mask, bool)
            view._table = table
        xi = min(max(int(round(xy[0])), 0), view.camera.width - 1)
        yi = min(max(int(round(xy[1])), 0), view.camera.height - 1)
        return bool(view._table[yi, xi]) and not view.blind[yi, xi]

    def _spot_on_object(self, view: View, xy) -> tuple[Spot | None, str]:
        """Where the pixel's ray enters the object outlined there (or None, and why not)."""
        camera = view.camera
        start = self._by_pixel(view.cam, xy)
        if isinstance(start, Thing):
            return None, "nothing is outlined there"
        thing, shape, sights = self._measure(start, list(ORDER), remember=False)
        if not thing.found or shape is None:
            return None, f"the object there could not be measured ({thing.why_missing})"
        if max(shape.size[:2]) > MAX_OBJECT:
            return None, "the outline there is larger than any object (the table, or a mat on it)"
        if shape.single and min(shape.size[:2]) < THIN:
            return None, "the outline there is only a thin strip (an edge or a line on the table)"
        point = None
        if len(sights) >= 2:
            point, _ = hull.surface_along(sights, 0, xy, self.rig.table_z, top=shape.top)
        if point is None:
            point = _ray_into_box(camera, xy, shape)
        if point is None:
            return None, "the pixel's ray misses the measured object"
        name = f"Thing#{thing.id} '{thing.label}'" if thing.id else f"the object outlined there ({start.mask.label})"
        dist = float(np.linalg.norm(point - camera.position))
        return Spot(tuple(round(float(v), 4) for v in point), view.cam, xy,
                    f"{name}, {len(thing.views)} view{'s' if len(thing.views) != 1 else ''}",
                    warning=thing.warning or None, mm_per_px=round(1000.0 * dist / camera.focal, 1)), ""


def _ray_into_box(camera: Camera, xy, shape: hull.Shape) -> np.ndarray | None:
    """Where a pixel's ray first meets a one-view object's box (top, then sides)."""
    origin, d = camera.ray(xy)
    t = math.radians(shape.yaw or 0.0)
    rot = np.array([[math.cos(t), math.sin(t), 0.0], [-math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])
    c = np.array([shape.center[0], shape.center[1], 0.5 * (shape.top + shape.bottom)])
    o = rot @ (origin - c)
    v = rot @ d
    half = 0.5 * np.array([shape.size[0], shape.size[1], shape.top - shape.bottom])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (-half - o) / v
        t2 = (half - o) / v
    near = np.nanmax(np.minimum(t1, t2))
    far = np.nanmin(np.maximum(t1, t2))
    if not (far >= near > 0):
        return None
    return origin + near * d


def _on_table(camera: Camera, xy, why: str, top: float = TABLE_Z, area: tuple | None = None) -> Spot:
    spot = on_plane(camera, xy, top, "the table top", table_z=top, area=area)
    note = f"{why}: assumed the table top; for a point on an object give z= or pair="
    spot.warning = note if spot.warning is None else f"{note}; {spot.warning}"
    return spot


def _side(normal) -> str:
    """Name of the world direction nearest an outward xy direction."""
    x, y = float(normal[0]), float(normal[1])
    if abs(x) >= abs(y):
        return "+x (right)" if x > 0 else "-x (left)"
    return "+y (far)" if y > 0 else "-y (near)"


def _round_err(err) -> float | None:
    if err is None or not math.isfinite(err):
        return None
    return round(float(err), 1)


def _covering(arm: str, cam: str, what: str) -> str:
    """'the left arm covers <what> in the head picture' (the gripper, in its own wrist camera's)."""
    if cam == f"{arm}_wrist":
        return f"the {arm} gripper covers {what} in its own {cam} picture"
    return f"the {arm} arm covers {what} in the {cam} picture"


def _clicked(prompt: dict) -> tuple[float, float] | None:
    """The one pixel an outline was clicked at (find's at=, or measure's (cam, (x, y))), if it was."""
    points = prompt.get("points") or []
    if len(points) != 1 or list(prompt.get("labels") or [1]) != [1] or prompt.get("box") is not None:
        return None
    return float(points[0][0]), float(points[0][1])


def _cams(cams) -> list[str]:
    if cams is None or cams in ("auto", "all"):
        return list(ORDER)
    names = [cams] if isinstance(cams, str) else list(cams)
    out: list[str] = []
    for c in names:
        name = check_cam(c)
        if name not in out:
            out.append(name)
    if not out:
        raise Refused("measure: cams is 'auto' or a list of camera names")
    return out


def _describe(target) -> str:
    if isinstance(target, str):
        return repr(target)
    if isinstance(target, Thing):
        return f"Thing#{target.id}"
    if isinstance(target, Mask):
        return f"Mask#{target.id}"
    if isinstance(target, (list, tuple)) and target and all(isinstance(m, Mask) for m in target):
        return "[" + ", ".join(f"Mask#{m.id}" for m in target) + "]"
    return repr(target)[:80]


def _prompt(text, at, points, labels, box) -> tuple[dict, str]:
    """segmenter prompt arguments and a short label for the outlines they give."""
    if text is not None and any(v is not None for v in (at, points, box)):
        raise Refused("find: give text, or at= / points= / box= (not text together with them)")
    if at is not None:
        if points is not None:
            raise Refused("find: give at= or points=, not both")
        points, labels = [at], [1]
    if text is not None:
        if not isinstance(text, str) or not text.strip():
            raise Refused("find: text is a short noun phrase, e.g. 'red cup'")
        return {"text": text.strip()}, text.strip()
    if points is None and box is None:
        raise Refused("find: give text, at=(x, y), points=[(x, y), ...] or box=(x0, y0, x1, y1)")
    out: dict = {}
    parts_ = []
    if points is not None:
        pts = np.asarray(points, float).reshape(-1, 2) if np.size(points) else np.zeros((0, 2))
        if not len(pts) or not np.all(np.isfinite(pts)):
            raise Refused("find: points are [(x, y), ...] pixels")
        labs = [1] * len(pts) if labels is None else [int(v) for v in labels]
        if len(labs) != len(pts) or any(v not in (0, 1) for v in labs):
            raise Refused("find: labels are one 1 (on the object) or 0 (not on it) per point")
        out["points"] = [(float(x), float(y)) for x, y in pts]
        out["labels"] = labs
        on = [p for p, v in zip(out["points"], labs) if v == 1]
        parts_.append(f"at ({on[0][0]:.0f}, {on[0][1]:.0f})" if len(pts) == 1 else
                      f"{len(on)}+/{len(pts) - len(on)}- points")
    if box is not None:
        b = np.asarray(box, float).reshape(-1)
        if b.size != 4 or not np.all(np.isfinite(b)) or b[2] <= b[0] or b[3] <= b[1]:
            raise Refused("find: box is (x0, y0, x1, y1) with x1 > x0 and y1 > y0")
        out["box"] = tuple(int(round(v)) for v in b)
        parts_.append("box ({}, {})-({}, {})".format(*out["box"]))
    return out, " + ".join(parts_)




# -- General Calibrated Multi-Camera Pure-RGB & RGB-D Base --
from nativerua.robot.perception.cameras import triangulate as _ray_triangulate
from nativerua.robot.perception.rgb.segmenter import LocalGeometricSegmenter, LocalRGBSegmenter
TEXT_MIN_SCORE = 0.25
CANDIDATE_MIN_SCORE = 0.10
TEXT_MAX = 8
SAME_OUTLINE_IOU = 0.85
#: An outline covering more of the picture than this is a wall, the floor or the counter, not an object.
MAX_PICTURE_SHARE = 0.85
#: An outline lying this much on the robot, with a score below ROBOT_SCORE, shows the robot.
ON_ROBOT = 0.5
ROBOT_SCORE = 0.5
KEEP_MASKS = 400
#: Depth readings (m) outside this range are none.
NEAR, FAR = 0.02, 8.0
#: Points of one outline farther than this (m, or OUTLIER_MADS deviations) from its median depth are
#: background seen past the object's edge.
OUTLIER_M = 0.04
OUTLIER_MADS = 4.0
#: Outlines of one object in two cameras: their point sets' middles agree within this (m), or
#: within SAME_SHARE of the object's size.
SAME_M = 0.06
SAME_SHARE = 0.5
#: Other instances are listed when they score at least OTHER_SCORE (at most OTHER_MAX).
OTHER_SCORE = 0.4
OTHER_MAX = 4
#: Footprints this close to square are round (any grasp yaw).
ROUND_RATIO = 1.15
#: Percentiles of the points taken as the extent (the outermost points are often edge noise).
LOW_Q, HIGH_Q = 3.0, 97.0
#: A re-measured object this far (m) from where it was has moved.
MOVED = 0.015
#: A close that holds carries the measured thing nearest the grasp point (within CARRY_GAP_M of its
#: extent: half its length across, its height; not longer than CARRY_MAX_M, which is a fixture), and
#: the other measurements of it (centres within SAME_M, about its size).
CARRY_GAP_M = 0.03
CARRY_MAX_M = 0.6
#: The name of the hand of a host that binds one ``hand`` (see DepthScene.bind).
HAND = "hand"
#: Depth readings of a pixel are the median of this window (pixels) that lie on the pixel's surface.
WINDOW = 5
#: An object whose points lie on the surface around its outlines (FLUSH_SHARE of them within FLUSH_M
#: of it, and 95 % within THIN_M), fitted to the band RING_GAP..RING_GAP + RING_PX pixels out
#: (SURFACE_SHARE of it on that surface), does not stand out in depth: it is flat, or the depth
#: picture sees through it (clear plastic, glass).
RING_GAP, RING_PX = 2, 6
FLUSH_M = 0.004
FLUSH_SHARE = 0.6
SURFACE_SHARE = 0.5
#: An object measured less than THIN_M tall (only its top shows) whose level surroundings lie
#: TOP_ONLY_M (from, to) below it: the note says how much lower.
THIN_M = 0.006
TOP_ONLY_M = (0.006, 0.15)
#: Two rays of one point pass closer than this (m); views less than PAIR_MIN_DEG apart leave the
#: distance along them uncertain; a ray this flat (degrees) grazes a plane.
PAIR_GAP_M = 0.005
PAIR_MIN_DEG = 3.0
GRAZING_DEG = 10.0


def closing_yaw_robocasa(direction_xy) -> float:
    """Yaw at which a gripper pointing down closes along ``direction_xy`` (RoboCasa: at yaw 0 the
    fingers close along the world y axis), in (-90, 90]."""
    dx, dy = float(direction_xy[0]), float(direction_xy[1])
    yaw = math.degrees(math.atan2(-dx, dy))
    while yaw <= -90.0:
        yaw += 180.0
    while yaw > 90.0:
        yaw -= 180.0
    return round(yaw, 1)


@dataclass
class DepthView:
    """One camera's pictures at one step."""

    cam: str
    image: np.ndarray  # RGB uint8 (H, W, 3)
    depth: np.ndarray  # float32 (H, W): metres along the optical axis
    camera: Camera
    robot: np.ndarray  # bool (H, W): the robot's own pixels
    step: int = 0
    frame_id: str = ""  # the pictures' own name, from a robot that names its frames (the real one)
    table_z: float = 0.005
    table_xy: tuple[tuple[float, float], tuple[float, float]] = ((-0.10, 0.95), (-0.55, 0.55))
    _blind: np.ndarray | None = field(default=None, init=False, repr=False)
    _lab: np.ndarray | None = field(default=None, init=False, repr=False)

    @property
    def has_depth(self) -> bool:
        return False

    @property
    def blind(self) -> np.ndarray:
        if self._blind is None:
            if np.any(self.robot):
                self._blind = cv2.dilate(self.robot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            else:
                self._blind = self.robot
        return self._blind

    @property
    def lab(self) -> np.ndarray:
        if self._lab is None:
            self._lab = cv2.cvtColor(self.image, cv2.COLOR_RGB2LAB)
        return self._lab

    def valid(self) -> np.ndarray:
        d = self.depth
        return np.isfinite(d) & (d > NEAR) & (d < FAR)

    def back_project(self, xs: np.ndarray, ys: np.ndarray, depth: np.ndarray) -> np.ndarray:
        cam = self.camera
        local = np.stack([(xs - cam.cx) / cam.fx * depth, -(ys - cam.cy) / cam.fy * depth, -depth], axis=1)
        return local @ cam.pose[:3, :3].T + cam.pose[:3, 3]

    def points(self, pixels: np.ndarray, *, robot_too: bool = False) -> np.ndarray:
        """World points (N, 3) of an outline's pixels that have depth, background past the edge left out."""
        if not self.has_depth:
            m_rgb = np.asarray(pixels, bool)
            if not robot_too:
                m_rgb = m_rgb & ~self.robot
            if np.count_nonzero(m_rgb) < MIN_PIXELS:
                return np.zeros((0, 3))
            sight = hull.Sight(self.cam, self.camera, m_rgb, None if robot_too else self.blind, self.table_xy)
            sh = hull.single(sight, floor=self.table_z)
            if sh.ok and sh.center is not None and sh.size is not None and sh.top is not None and sh.bottom is not None:
                pts_solid = solid_points(sh.center, sh.size, sh.yaw, sh.round, sh.bottom, sh.top)
                if sh.surface is not None and len(sh.surface):
                    return np.vstack([pts_solid, sh.surface])
                return pts_solid
            ys_p, xs_p = np.nonzero(m_rgb)
            on_p = self.camera.on_plane(np.column_stack([xs_p, ys_p]).astype(float), self.table_z)
            return on_p[np.isfinite(on_p).all(axis=1)]
        m = np.asarray(pixels, bool) & self.valid()
        if not robot_too:
            m &= ~self.robot
        inner = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if np.count_nonzero(inner) >= max(MIN_PIXELS, 0.3 * np.count_nonzero(m)):
            m = inner
        ys, xs = np.nonzero(m)
        if not len(xs):
            return np.zeros((0, 3))
        d = self.depth[ys, xs].astype(float)
        mid = float(np.median(d))
        mad = 1.4826 * float(np.median(np.abs(d - mid)))
        keep = np.abs(d - mid) <= max(OUTLIER_M, OUTLIER_MADS * mad)
        return self.back_project(xs[keep].astype(float), ys[keep].astype(float), d[keep])

    def ring(self, pixels: np.ndarray) -> np.ndarray:
        """World points (N, 3) of the band of pixels around an outline (RING_GAP to RING_GAP + RING_PX
        pixels out), the robot left out."""
        m = np.asarray(pixels, bool).astype(np.uint8)
        near = cv2.dilate(m, np.ones((2 * RING_GAP + 1,) * 2, np.uint8)).astype(bool)
        far = cv2.dilate(m, np.ones((2 * (RING_GAP + RING_PX) + 1,) * 2, np.uint8)).astype(bool)
        ys, xs = np.nonzero(far & ~near & self.valid() & ~self.robot)
        return self.back_project(xs.astype(float), ys.astype(float), self.depth[ys, xs].astype(float))

    def depth_at(self, xy, *, robot_too: bool = False) -> float | None:
        """Depth (m) at a pixel: the median of the readings in a small window that lie within 2 cm of
        the pixel's own (an edge does not mix two surfaces).  Robot pixels count only when the pixel
        itself shows the robot."""
        h, w = self.depth.shape
        xi, yi = int(round(float(xy[0]))), int(round(float(xy[1])))
        if not (0 <= xi < w and 0 <= yi < h):
            return None
        r = WINDOW // 2
        rows, cols = slice(max(0, yi - r), min(h, yi + r + 1)), slice(max(0, xi - r), min(w, xi + r + 1))
        d = self.depth[rows, cols]
        ok = self.valid()[rows, cols]
        if not (robot_too or self.robot[yi, xi]):
            ok &= ~self.robot[rows, cols]
        if not np.count_nonzero(ok):
            return None
        if ok[yi - rows.start, xi - cols.start]:
            ok &= np.abs(d - self.depth[yi, xi]) < 0.02
        return float(np.median(d[ok]))


@dataclass
class _DepthRecord:
    thing: Thing
    points: np.ndarray
    text: str | None
    moved: np.ndarray | None = None  # where the hand has taken it since it was measured (4x4)


@dataclass
class _Candidate:
    view: DepthView
    pixels: np.ndarray
    score: float
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    @property
    def middle(self) -> np.ndarray | None:
        return None if len(self.points) == 0 else np.median(self.points, axis=0)

    @property
    def span(self) -> float:
        if len(self.points) < 2:
            return 0.0
        lo, hi = np.percentile(self.points, [LOW_Q, HIGH_Q], axis=0)
        return float(np.linalg.norm(hi - lo))


class DepthScene:
    def __init__(self, url: str = "local", *, cams: list[str], check_cam: Callable[[str], str], log=None,
                 client: LocalGeometricSegmenter | None = None, closing_yaw: Callable = closing_yaw_robocasa):
        self.log = log or (lambda event: None)
        self.sam = client or LocalGeometricSegmenter()
        try:
            health = self.sam.health()
        except SegmentationUnavailable as exc:
            raise RuntimeError(f"the segmenter service at {url} is not answering ({exc})") from None
        if not health.get("ok"):
            raise RuntimeError(f"the segmenter service at {url} is not ready: {health}")
        self.cams = list(cams)
        self.check_cam = check_cam
        self.closing_yaw = closing_yaw
        self.get_views: Callable[..., dict[str, DepthView]] | None = None
        self.masks: OrderedDict[int, tuple[Mask, DepthView]] = OrderedDict()
        self.records: dict[int, _Record] = {}
        self.carried: dict[int, np.ndarray] = {}  # Thing id -> the grasp pose it has moved with since
        self.by_hand: dict[int, str] = {}  # Thing id -> the hand that carries it
        self.hands: dict[str, Callable[[], np.ndarray]] = {}
        self.next_mask = 1
        self.next_thing = 1
        self._pool = ThreadPoolExecutor(max_workers=len(self.cams), thread_name_prefix="seg")

    def bind(self, get_views: Callable[..., dict[str, DepthView]],
             hand: Callable[[], np.ndarray] | None = None, *,
             hands: dict[str, Callable[[], np.ndarray]] | None = None) -> None:
        """``get_views(cams)``: the pictures of the cameras named (a host whose pictures are dear
        renders only those); ``hand()``: the grasp pose now, for a host that says when the fingers
        close on something (``grasped``) and let go (``released``); ``hands``: those of a host with
        more than one hand, by the name it gives with those calls."""
        self.get_views = get_views
        self.hands = dict(hands or {})
        if hand is not None:
            self.hands[HAND] = hand

    def close(self) -> None:
        self._pool.shutdown(wait=False)
        self.sam.close()

    # -- outlines --------------------------------------------------------------------------------
    def views(self, cams) -> dict[str, DepthView]:
        return self.get_views(list(cams))

    def view(self, cam: str) -> DepthView:
        views = self.views([cam])
        if cam not in views:
            raise Refused(f"no {cam} picture now")
        return views[cam]

    def segment(self, view: DepthView, **prompt) -> list:
        t0 = time.monotonic()
        if prompt.get("points"):
            h, w = view.image.shape[:2]
            prompt["points"] = [(min(max(float(x), 0.0), w - 1.0), min(max(float(y), 0.0), h - 1.0))
                                for x, y in prompt["points"]]
        try:
            if getattr(self.sam, "accepts_view", False):
                found = self.sam.segment(view.image, view=view, **prompt)
            else:
                found = self.sam.segment(view.image, **prompt)
        except SegmentationUnavailable as exc:
            raise Refused(f"the segmenter service is not answering right now ({exc}); try again in a moment") from None
        except SegmentationError as exc:
            raise Refused(f"segmenter refused the request: {exc}") from None
        self.log({"kind": "seg", "cam": view.cam, "prompt": {k: v for k, v in prompt.items() if v is not None},
                  "found": len(found), "s": round(time.monotonic() - t0, 3)})
        return found

    def register(self, view: DepthView, pixels: np.ndarray, label: str, score: float, prompt: dict) -> Mask:
        area = int(np.count_nonzero(pixels))
        ys, xs = np.nonzero(pixels)
        share = float(np.count_nonzero(pixels & view.robot)) / max(area, 1)
        mask = Mask(id=self.next_mask, cam=view.cam, label=label, score=round(float(score), 3), pixels=pixels,
                    box=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                    centroid=(round(float(xs.mean()), 1), round(float(ys.mean()), 1)), area=area, seq=view.step,
                    robot_share=round(share, 3), prompt=prompt, frame_id=view.frame_id)
        self.next_mask += 1
        self.masks[mask.id] = (mask, view)
        while len(self.masks) > KEEP_MASKS:
            self.masks.popitem(last=False)
        return mask

    def find(self, cam: str, text=None, *, at=None, points=None, labels=None, box=None) -> MaskList:
        prompt, label = _prompt(text, at, points, labels, box)
        view = self.view(cam)
        found = self.segment(view, **prompt)
        if "text" in prompt:
            found = [s for s in found if s.score >= TEXT_MIN_SCORE]
        kept: list = []
        for seg in sorted(found, key=lambda s: -s.score):
            if seg.area < MIN_PIXELS or any(iou(seg.mask, k.mask) > SAME_OUTLINE_IOU for k in kept):
                continue
            kept.append(seg)
        if "text" in prompt:
            kept = kept[:TEXT_MAX]
        shown = {k: v for k, v in prompt.items() if v is not None}
        return MaskList(self.register(view, seg.mask.astype(bool), label, seg.score, shown) for seg in kept)

    def known(self, mask: Mask) -> tuple[Mask, DepthView]:
        entry = self.masks.get(getattr(mask, "id", None))
        if entry is None:
            raise Refused(f"Mask#{getattr(mask, 'id', '?')} is not known (too old, or not from find)")
        return entry

    # -- measuring -------------------------------------------------------------------------------
    def measure(self, target, *, cams="auto") -> Thing:
        allowed = self._cams(cams)
        t0 = time.monotonic()
        prior = None
        if isinstance(target, Thing):
            prior = self.records.get(target.id)
            near = np.asarray(target.center_xyz, float) if target.center_xyz is not None else None
            if prior is not None and (prior.moved is not None or target.id in self.carried):
                near = self._place(target.id, prior)  # the hand has carried it since it was measured
            keep = target.id if prior else None
            text = prior.text if prior else (None if target.label.startswith("at (") else target.label)
            if text:
                thing = self._by_words(text, allowed, near=near, keep_id=keep)
                if not thing.found and near is not None:
                    thing = self._by_place_instead(thing, near, allowed, target, text, keep)
            elif near is not None:
                thing = self._by_place(near, allowed, target.label, keep_id=keep)
            else:
                raise Refused("measure: that Thing was not found; measure words, a Mask or a pixel instead")
        elif isinstance(target, str):
            thing = self._by_words(target, allowed)
        elif isinstance(target, Mask):
            mask, view = self.known(target)
            first = _Candidate(view, mask.pixels, mask.score)
            first.points = view.points(mask.pixels)
            cands, masks = self._more_views([first], allowed, mask.label)
            thing = self._from_candidates(cands, mask.label, text=mask.prompt.get("text"),
                                          masks={view.cam: mask, **masks})
        elif isinstance(target, (tuple, list)) and len(target) == 2 and isinstance(target[0], str):
            thing = self._by_pixel(self.check_cam(target[0]), target[1], allowed)
        elif isinstance(target, (tuple, list)) and target and all(isinstance(m, Mask) for m in target):
            pairs = [self.known(m) for m in target]
            if len({m.cam for m, _ in pairs}) != len(pairs):
                raise Refused("measure: give at most one Mask per camera (all of the same object)")
            thing = self._from_candidates([_Candidate(v, m.pixels, m.score) for m, v in pairs], pairs[0][0].label,
                                          text=pairs[0][0].prompt.get("text"), masks={v.cam: m for m, v in pairs})
        else:
            raise Refused("measure: target is words ('red mug'), a Mask, (cam, (x, y)), a list of Masks of one "
                          "object in different cameras, or a Thing measured before")
        if prior is not None and thing.found and prior.thing.center_xyz is not None:
            moved = float(np.linalg.norm(np.asarray(thing.center_xyz) - np.asarray(prior.thing.center_xyz)))
            if moved > MOVED:
                thing.notes.insert(0, f"moved {100 * moved:.1f} cm since it was measured")
        hand = self.hands.get(self.by_hand.get(thing.id, HAND))
        if thing.found and thing.id in self.carried and hand is not None:
            self.carried[thing.id] = np.asarray(hand(), float).copy()  # measured where the hand has it
        self.log({"kind": "measure", "target": _describe(target), "id": thing.id, "found": thing.found,
                  "views": thing.views, "center": thing.center_xyz, "size": thing.size,
                  "s": round(time.monotonic() - t0, 3)})
        return thing

    def things(self) -> list[Thing]:
        return [self.records[i].thing for i in sorted(self.records)]

    # -- what the hand carries -------------------------------------------------------------------
    def grasped(self, tcp, hand: str = HAND, thing: int | None = None) -> None:
        """The fingers of ``hand`` closed and hold something at grasp pose ``tcp``: the measured thing
        nearest the grasp point (``thing``: the motion driver's pick, when it is about there), and the
        other measurements of it, moves with the hand till ``released``."""
        tcp = np.asarray(tcp, float)
        self.released(tcp, hand)
        p, best = tcp[:3, 3], None
        for thing_id, rec in self.records.items():
            c, size = self._place(thing_id, rec), rec.thing.size
            if c is None or size is None or size[0] > CARRY_MAX_M:
                continue
            reach = 0.5 * size[0] + CARRY_GAP_M
            d = math.hypot(p[0] - c[0], p[1] - c[1])
            rank = (thing_id != thing, d / reach)
            if d <= reach and abs(p[2] - c[2]) <= 0.5 * size[2] + CARRY_GAP_M and (best is None or rank < best[0]):
                best = (rank, c, size[0], thing_id)
        if best is None:
            return
        _, c, length, caught = best
        for thing_id, rec in self.records.items():
            other = self._place(thing_id, rec)
            if other is None or float(np.linalg.norm(other - c)) > SAME_M \
                    or not 0.5 * length - 0.02 <= rec.thing.size[0] <= 1.5 * length + 0.02:
                continue
            if thing_id in self.carried and self.by_hand.get(thing_id, HAND) != hand:
                if thing_id != caught:
                    continue  # what the other hand carries
                self._let_go(thing_id)  # taken from the other hand: where that hand has it now
            self.carried[thing_id] = tcp.copy()
            self.by_hand[thing_id] = hand
        self.log({"kind": "carry", "held": self._held_by(hand), **({"hand": hand} if hand != HAND else {})})

    def released(self, tcp, hand: str = HAND) -> None:
        """``hand`` let go at grasp pose ``tcp`` (or what it held slipped out): what it carried is taken
        to be where the hand brought it."""
        held = self._held_by(hand)
        if not held:
            return
        for thing_id in held:
            self._let_go(thing_id, tcp)
        self.log({"kind": "carry", "set": held, **({"hand": hand} if hand != HAND else {})})

    def _held_by(self, hand: str) -> list[int]:
        return sorted(i for i in self.carried if self.by_hand.get(i, HAND) == hand)

    def _let_go(self, thing_id: int, tcp=None) -> None:
        """It is no longer carried: where its hand has it (at grasp pose ``tcp``, else that hand's now)."""
        grasp, hand = self.carried.pop(thing_id), self.by_hand.pop(thing_id, HAND)
        if tcp is None:
            now = self.hands.get(hand)
            if now is None:
                return
            tcp = now()
        rec = self.records.get(thing_id)
        if rec is not None:
            move = np.asarray(tcp, float) @ np.linalg.inv(grasp)
            rec.moved = move if rec.moved is None else move @ rec.moved

    def _place(self, thing_id: int, rec: _Record) -> np.ndarray | None:
        """Where a measured thing is taken to be now: where it was measured, or where the hand has
        taken it since (and, while it holds it, where the hand is now)."""
        if not rec.thing.found or rec.thing.center_xyz is None:
            return None
        c, move = np.asarray(rec.thing.center_xyz, float), rec.moved
        hand = self.hands.get(self.by_hand.get(thing_id, HAND))
        if thing_id in self.carried and hand is not None:
            now = np.asarray(hand(), float) @ np.linalg.inv(self.carried[thing_id])
            move = now if move is None else now @ move
        return c if move is None else move[:3, :3] @ c + move[:3, 3]

    def _cams(self, cams) -> list[str]:
        if cams is None or cams in ("auto", "all"):
            return list(self.cams)
        names = [cams] if isinstance(cams, str) else list(cams)
        out: list[str] = []
        for c in names:
            name = self.check_cam(c)
            if name not in out:
                out.append(name)
        if not out:
            raise Refused("measure: cams is 'auto' or a list of camera names")
        return out

    def _instances(self, view: DepthView, segments) -> list[_Candidate]:
        kept: list[_Candidate] = []
        for seg in sorted(segments, key=lambda s: -s.score):
            if seg.score < TEXT_MIN_SCORE:
                continue
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size:
                continue
            if any(iou(m, k.pixels) > SAME_OUTLINE_IOU for k in kept):
                continue
            if np.count_nonzero(m & view.robot) >= ON_ROBOT * area and seg.score < ROBOT_SCORE:
                continue
            cand = _Candidate(view, m, float(seg.score))
            cand.points = view.points(m)
            if len(cand.points) >= MIN_PIXELS // 2:
                kept.append(cand)
        return kept[:TEXT_MAX]

    def _by_words(self, text: str, allowed: list[str], *, near: np.ndarray | None = None,
                  keep_id: int | None = None) -> Thing:
        text = (text or "").strip()
        if not text:
            raise Refused("measure: the words name the object, e.g. 'red mug'")
        views = self.views(allowed)
        present = [views[c] for c in allowed if c in views]
        if not present:
            raise Refused("no pictures from those cameras now")
        jobs = {v.cam: self._pool.submit(self.segment, v, text=text, min_score=CANDIDATE_MIN_SCORE, max_masks=TEXT_MAX)
                for v in present}
        answers = {cam: job.result() for cam, job in jobs.items()}
        found = {v.cam: self._instances(v, answers[v.cam]) for v in present}
        groups = _group([c for cam in found for c in found[cam]])
        if not groups:
            return Thing(id=0, label=text, found=False,
                         why_missing=f"no '{text}' outlined in {', '.join(v.cam for v in present)}",
                         notes=["the words find by appearance: name how it looks (colour, shape, what it is), or "
                                "point at it: robot.measure((cam, (x, y)))"])
        if near is not None:
            pick = min(groups, key=lambda g: float(np.linalg.norm(_middle(g) - near)))
        else:
            pick = max(groups, key=lambda g: (max(c.score for c in g), len(g)))
        masks = {c.view.cam: self.register(c.view, c.pixels, text, c.score, {"text": text}) for c in pick}
        if not any(v.has_depth for v in present) and len(pick) == 1 and len(present) > 1:
            pick, extra_masks = self._more_views(pick, allowed, text, text_answers=answers)
            masks.update(extra_masks)
        others = [g for g in groups if g is not pick and max(c.score for c in g) >= OTHER_SCORE]
        notes = []
        if others:
            listed = "; ".join(f"at ({m[0]:.2f}, {m[1]:.2f}, {m[2]:.2f}) score {max(c.score for c in g):.2f}"
                               for g in others[:OTHER_MAX] for m in [_middle(g)])
            more = f" and {len(others) - OTHER_MAX} more" if len(others) > OTHER_MAX else ""
            notes.append(f"other '{text}' seen: {listed}{more}")
        return self._from_candidates(pick, text, text=text, masks=masks, notes=notes, keep_id=keep_id)

    def _outline_at(self, view: DepthView, px) -> _Candidate | None:
        """The best outline segmenter gives for a point prompt that covers the pixel itself."""
        h, w = view.depth.shape
        xi, yi = int(round(float(px[0]))), int(round(float(px[1])))
        if not (0 <= xi < w and 0 <= yi < h):
            return None
        best = None
        for seg in self.segment(view, points=[(float(px[0]), float(px[1]))]):
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size or not seg.mask[yi, xi]:
                continue
            if best is None or seg.score > best.score:
                best = _Candidate(view, m, float(seg.score))
        if best is not None:
            best.points = view.points(best.pixels)
        return best

    def _more_views(self, cands: list[_Candidate], allowed: list[str], label: str, *,
                    center: np.ndarray | None = None,
                    text_answers: dict | None = None) -> tuple[list[_Candidate], dict[str, Mask]]:
        """The same object in the other cameras: segmenter prompted at the pixel where its middle (or
        ``center``) appears there, kept when the outline's points lie around the same place."""
        views = self.views(allowed)
        if cands and not any(c.view.has_depth for c in cands):
            first_c = cands[0]
            first_m = parts(first_c.pixels)
            first_sight = hull.Sight(first_c.view.cam, first_c.view.camera, first_m, first_c.view.blind, first_c.view.table_xy)
            col = colour_of(first_c.view.lab, first_m, first_c.view.blind)
            matcher = Matcher(self.segment, first_sight, col, text=label if text_answers is not None else None,
                              floor=first_c.view.table_z, text_min_score=CANDIDATE_MIN_SCORE)
            found, masks = list(cands), {}
            have = {c.view.cam for c in cands}
            clicks = [center] if center is not None else ()
            for cam_name in allowed:
                other = views.get(cam_name)
                if cam_name in have or other is None:
                    continue
                t_found = text_answers.get(cam_name) if isinstance(text_answers, dict) else None
                cand_match = matcher.find_in(other, text_found=t_found, clicks=clicks)
                if cand_match is not None:
                    nc = _Candidate(other, cand_match.mask, cand_match.score)
                    nc.points = other.points(cand_match.mask)
                    found.append(nc)
                    masks[cam_name] = self.register(other, cand_match.mask, label, cand_match.score,
                                                    {"same as": first_c.view.cam, "by": cand_match.how})
            return found, masks
        if center is None:
            if not cands or cands[0].middle is None:
                return cands, {}
            center = np.median(np.concatenate([c.points for c in cands if len(c.points)]), axis=0)
        have = {c.view.cam for c in cands}
        span = max([c.span for c in cands] + [0.0])
        found, masks = list(cands), {}
        todo = [views[c] for c in allowed if c in views and c not in have]
        pixels = {v.cam: v.camera.pixel(center) for v in todo}
        jobs = {v.cam: self._pool.submit(self._outline_at, v, pixels[v.cam]) for v in todo if pixels[v.cam] is not None}
        for cam, job in jobs.items():
            cand = job.result()
            if cand is None or cand.middle is None:
                continue
            if float(np.linalg.norm(cand.middle - center)) > max(SAME_M, SAME_SHARE * max(span, cand.span)):
                continue
            found.append(cand)
            masks[cam] = self.register(cand.view, cand.pixels, label, cand.score,
                                       {"points": [tuple(round(v, 1) for v in pixels[cam])], "labels": [1]})
        return found, masks

    def _by_place(self, center: np.ndarray, allowed: list[str], label: str, *, keep_id: int | None,
                  text: str | None = None) -> Thing:
        cands, masks = self._more_views([], allowed, label, center=center)
        if not cands:
            return Thing(id=0, label=label, found=False, why_missing="nothing is outlined where it was (it may have "
                         "moved): measure it by words or at a pixel")
        return self._from_candidates(cands, label, text=text, masks=masks, keep_id=keep_id)

    def _by_place_instead(self, missed: Thing, near: np.ndarray, allowed: list[str], target: Thing, text: str,
                          keep: int | None) -> Thing:
        """A Thing the words no longer outline (seen from close by or from above it can look different):
        outlined where it was instead, if what is there has about its size."""
        before = self.records.get(keep) if keep else None
        placed = self._by_place(near, allowed, target.label, keep_id=keep, text=text)
        if not placed.found:
            return missed
        was, now = max(target.size or (0.0,)), max(placed.size or (0.0,))
        if was and not (0.5 * was - 0.02 <= now <= 1.5 * was + 0.02):
            if before is not None:
                self.records[keep] = before
            else:
                self.records.pop(placed.id, None)
            missed.notes.append(f"where it was, something {100 * now:.0f} cm across is outlined (it was "
                                f"{100 * was:.0f} cm): it may have moved")
            return missed
        placed.notes.insert(0, f"the words '{text}' outlined nothing now: this is what is outlined where it was "
                               "measured - check the outline")
        return placed

    def _by_pixel(self, cam: str, xy, allowed: list[str]) -> Thing:
        view = self.view(cam)
        try:
            x, y = float(xy[0]), float(xy[1])
        except (TypeError, ValueError, IndexError):
            raise Refused("measure((cam, (x, y))): (x, y) is a pixel") from None
        xi, yi = int(round(x)), int(round(y))
        best = None
        for seg in self.segment(view, points=[(x, y)]):
            m = parts(seg.mask)
            area = int(np.count_nonzero(m))
            h, w = m.shape
            if area < MIN_PIXELS or area > MAX_PICTURE_SHARE * m.size or not (0 <= yi < h and 0 <= xi < w) \
                    or not seg.mask[max(0, yi - 2):min(h, yi + 3), max(0, xi - 2):min(w, xi + 3)].any():
                continue
            if best is None or seg.score > best[1]:
                best = (m, float(seg.score))
        label = f"at ({x:.0f}, {y:.0f})"
        if best is None:
            return Thing(id=0, label=label, found=False, why_missing=f"segmenter outlines no object at ({x:.0f}, {y:.0f}) "
                         f"in {cam}")
        mask = self.register(view, best[0], label, best[1], {"points": [(x, y)], "labels": [1]})
        first = _Candidate(view, best[0], best[1])
        first.points = view.points(best[0])
        cands, masks = self._more_views([first], allowed, label)
        return self._from_candidates(cands, label, masks={cam: mask, **masks})

    @staticmethod
    def _solve_rgb_shape(cands: list[_Candidate], notes: list[str] | None = None, *, prior_height: float | None = None) -> tuple[hull.Shape, list[hull.Sight]]:
        from nativerua.robot.perception.rgb.triangulation import triangulate_shape, triangulate_sights
        sights = [hull.Sight(c.view.cam, c.view.camera, parts(c.pixels), c.view.blind, c.view.table_xy) for c in cands]
        floor = cands[0].view.table_z
        if len(sights) >= 2:
            tri = triangulate_sights(sights, max_reprojection_error_px=6.5)
            sh = hull.shape(sights, floor)
            while sh.ok and len(sights) >= 3:
                worst = min(sights[1:], key=lambda s: sh.explained.get(s.cam, 0.0))
                if sh.explained.get(worst.cam, 0.0) >= 0.5:
                    break
                if notes is not None:
                    notes.append(f"left out the {worst.cam} outline: it does not fit the others")
                sights = [s for s in sights if s is not worst]
                sh = hull.shape(sights, floor)
            tri_valid_pre = bool(tri.get("valid") and "point_xyz" in tri)
            tri_z_pre = float(tri["point_xyz"][2]) if tri_valid_pre else floor
            if (not sh.ok or (tri_valid_pre and (tri_z_pre < floor - 0.02 or tri_z_pre > floor + 0.42))) and len(sights) >= 2:
                # Use uni-robot-agent multi-view metric ray triangulation for thin/elevated handles, lower drawers, or overhead cabinets
                sh_tri = triangulate_shape(sights, floor, max_reprojection_error_px=6.5)
                if sh_tri.ok:
                    sh = sh_tri
            if sh.ok and len(sights) == 2:
                tri_valid = bool(tri.get("valid") and "point_xyz" in tri)
                tri_z = float(tri["point_xyz"][2]) if tri_valid else floor
                if sh.center is not None and sh.bottom is not None and sh.top is not None and sh.bottom > floor + 1e-4:
                    base_probe = np.array([[sh.center[0], sh.center[1], floor + 0.015]])
                    slant_has_base = any(
                        s.steepness(sh.center) >= 20.0 and int(s.look(base_probe)[0]) == hull.IN
                        for s in sights
                    )
                    is_elevated_feature = tri_valid and (tri_z - floor) > 0.038 and not slant_has_base
                    if (sh.bottom - floor) <= 0.030 or ((sh.top - sh.bottom) <= 0.022 and not is_elevated_feature) or slant_has_base:
                        sh.bottom = float(floor)
                        h_full = max(float(sh.top - floor), 0.004)
                        sh.center = (float(sh.center[0]), float(sh.center[1]), float(floor + 0.5 * h_full))
                        sh.size = (float(sh.size[0]), float(sh.size[1]), h_full)
                        sh.notes = [n for n in sh.notes if not n.startswith("rests on something")]
                sh0 = hull.single(sights[0], floor)
                if sh0.ok and sh0.center is not None and sh.center is not None and not tri_valid:
                    xy_jump = float(np.hypot(sh.center[0] - sh0.center[0], sh.center[1] - sh0.center[1]))
                    if xy_jump > 0.085 and (sh.bottom - floor) > 0.040:
                        sh = sh0
                        sights = [sights[0]]
                # Never drop sights[0] (the primary camera clicked by the caller); only drop sights[1] if cut off & oversized
                if len(sights) == 2 and sights[0].whole and not sights[1].whole:
                    if sh0.ok and sh.size[0] > 1.55 * sh0.size[0]:
                        sh = sh0
                        sights = [sights[0]]
                if len(sights) == 2 and sh.ok and sh.center is not None and sh.size is not None and sh.top is not None:
                    for s_w in sights:
                        if ("wrist" in s_w.cam or "hand" in s_w.cam) and s_w.whole and s_w.steepness(sh.center) <= 38.0:
                            ys_w, xs_w = np.nonzero(s_w.mask & ~s_w.blind)
                            if len(xs_w) >= 40:
                                bw_w = float(xs_w.max() - xs_w.min() + 1)
                                bh_w = float(ys_w.max() - ys_w.min() + 1)
                                if 0.78 <= bw_w / max(bh_w, 1.0) <= 1.28 and sh.size[0] > 1.18 * sh.size[1]:
                                    z_ref = max(float(sh.bottom), float(sh.top) - 0.35 * float(sh.size[1]))
                                    pts_w = s_w.camera.on_plane(np.column_stack([xs_w, ys_w]).astype(float), z_ref)
                                    pts_w = pts_w[np.isfinite(pts_w).all(axis=1)]
                                    if len(pts_w) >= 20:
                                        fp_c = np.median(pts_w[:, :2], axis=0)
                                        diam = round(float(sh.size[1]), 4)
                                        sh.center = (float(fp_c[0]), float(fp_c[1]), float(sh.center[2]))
                                        sh.size = (diam, diam, float(sh.size[2]))
                                        sh.round = True
                            break
            if not sh.ok:
                sh = hull.single(sights[0], floor, height=prior_height)
                sights = sights[:1]
        else:
            sh = hull.single(sights[0], floor, height=prior_height)
        return sh, sights

    def _from_candidates(self, cands: list[_Candidate], label: str, *, text: str | None = None,
                         masks: dict[str, Mask], notes: list[str] | None = None, keep_id: int | None = None) -> Thing:
        notes = list(notes or [])
        if cands and not any(c.view.has_depth for c in cands):
            prior_rec = self.records.get(keep_id) if keep_id else None
            prior_h = float(prior_rec.thing.size[2]) if (prior_rec is not None and prior_rec.thing.size is not None and len(prior_rec.thing.views) >= 2) else None
            sh, sights = self._solve_rgb_shape(cands, notes, prior_height=prior_h)
            if not sh.ok or sh.center is None or sh.size is None or sh.top is None or sh.bottom is None:
                why = sh.notes[-1] if sh.notes else "no 3-D solid fits the outline"
                return Thing(id=0, label=label, found=False, masks=masks, frame_ids=_frame_ids(masks), why_missing=why, notes=notes)
            length, width, height = float(sh.size[0]), float(sh.size[1]), float(sh.size[2])
            is_round = bool(sh.round or (width > 0 and length / max(width, 1e-6) < ROUND_RATIO))
            rad = math.radians(float(sh.yaw or 0.0))
            minor = np.array([-math.sin(rad), math.cos(rad)])
            grip_yaw = None if is_round else self.closing_yaw(minor)
            step = max(c.view.step for c in cands)
            used_cams = [s.cam for s in sights]
            used_masks = {k: v for k, v in masks.items() if k in used_cams} or masks
            for n in sh.notes:
                if n not in notes:
                    notes.append(n)
            if len(sights) == 1 and len(self.cams) > 1:
                notes.append(f"seen by {sights[0].cam} only: its far side is hidden, so the centre may lie up to half its depth toward that camera")
            thing_id = keep_id or self.next_thing
            if keep_id is None:
                self.next_thing += 1
            lo_z, hi_z = float(sh.bottom), float(sh.top)
            thing = Thing(id=thing_id, label=label, found=True,
                          center_xyz=tuple(round(float(v), 4) for v in sh.center),
                          top=round(hi_z, 4), size=(round(length, 4), round(width, 4), round(height, 4)),
                          grip_yaw=grip_yaw, on=f"z {lo_z:.3f}", on_z=round(lo_z, 4), views=sorted(used_masks),
                          warning=None, masks=used_masks, seq=step, round=is_round, notes=notes, step=step,
                          frame_ids=_frame_ids(used_masks))
            pts = solid_points(sh.center, sh.size, sh.yaw, is_round, lo_z, hi_z)
            if sh.surface is not None and len(sh.surface):
                pts = np.vstack([pts, sh.surface])
            self.records[thing.id] = _DepthRecord(thing, pts, text)
            return thing
        clouds = []
        for c in cands:
            if not len(c.points):
                c.points = c.view.points(c.pixels)
            if len(c.points):
                clouds.append(c.points)
        if not clouds:
            return Thing(id=0, label=label, found=False, masks=masks, frame_ids=_frame_ids(masks),
                         why_missing="the outline has no depth readings off the robot (it may be on the robot or "
                         "too near the camera)")
        pts = np.concatenate(clouds)
        thing = self._thing(pts, label, masks, cands, notes, keep_id)
        self.records[thing.id] = _DepthRecord(thing, pts, text)
        return thing

    def _thing(self, pts: np.ndarray, label: str, masks: dict[str, Mask], cands, notes, keep_id) -> Thing:
        lo_z, hi_z = np.percentile(pts[:, 2], [LOW_Q, HIGH_Q])
        xy = pts[:, :2]
        mid = np.median(xy, axis=0)
        cov = np.cov((xy - mid).T) if len(xy) > 2 else np.eye(2)
        vals, vecs = np.linalg.eigh(cov)
        major, minor = vecs[:, 1], vecs[:, 0]
        a = (xy - mid) @ major
        b = (xy - mid) @ minor
        a_lo, a_hi = np.percentile(a, [LOW_Q, HIGH_Q])
        b_lo, b_hi = np.percentile(b, [LOW_Q, HIGH_Q])
        centre_xy = mid + major * (a_lo + a_hi) / 2.0 + minor * (b_lo + b_hi) / 2.0
        length, width = float(a_hi - a_lo), float(b_hi - b_lo)
        height = float(hi_z - lo_z)
        is_round = width > 0 and length / max(width, 1e-6) < ROUND_RATIO
        grip_yaw = None if is_round else self.closing_yaw(minor)
        step = max(c.view.step for c in cands)
        warning = None
        if len(pts) < 30:
            warning = f"only {len(pts)} depth points: measure again closer, or from another camera"
        around = surroundings([c.view.ring(c.pixels) for c in cands], pts)
        if around is not None and around.flush:
            level, z = around.level, around.z
            if level:
                said = (f"its depth points lie level with the surface around it (z {z:.3f}): it is flat, or the depth "
                        "picture sees through it (clear plastic, glass) - then its walls and top are not measured: "
                        "judge them from the colour pictures")
            else:
                said = ("its depth points lie on the surface behind it: it is flat on it, or the depth picture sees "
                        "through it (clear plastic, glass) - then it is not where it is measured: judge it from the "
                        "colour pictures")
            if warning is None:
                warning = said
            else:
                notes.append(said)
        elif around is not None and around.level and height < THIN_M and \
                TOP_ONLY_M[0] <= around.above <= TOP_ONLY_M[1]:
            notes.append(f"only its top shows in depth: the surface around it lies {100.0 * around.above:.1f} cm lower "
                         f"(z {around.z:.3f}), so it may be that thick (a board, a box seen from above) or stand on "
                         "something")
        if len(cands) == 1 and len(self.cams) > 1:
            notes.append(f"seen by {cands[0].view.cam} only: its far side is hidden, so the centre may lie up to "
                         "half its depth toward that camera")
        thing_id = keep_id or self.next_thing
        if keep_id is None:
            self.next_thing += 1
        return Thing(id=thing_id, label=label, found=True,
                     center_xyz=tuple(round(float(v), 4) for v in (centre_xy[0], centre_xy[1], (lo_z + hi_z) / 2.0)),
                     top=round(float(hi_z), 4), size=(round(length, 4), round(width, 4), round(height, 4)),
                     grip_yaw=grip_yaw, on=f"z {lo_z:.3f}", on_z=round(float(lo_z), 4), views=sorted(masks),
                     warning=warning, masks=masks, seq=step, round=is_round, notes=notes, step=step,
                     frame_ids=_frame_ids(masks))

    # -- points ------------------------------------------------------------------------------------
    def _spot_on_object_rgb(self, views: dict[str, DepthView], view: DepthView, xy: tuple[float, float]) -> tuple[Spot | None, str]:
        x, y = xy
        h, w = view.image.shape[:2]
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            return None, "off the picture"
        cache_key = (view.step, view.cam)
        cached = getattr(self, "_rgb_spot_cache", None)
        if not isinstance(cached, tuple) or len(cached) != 2 or cached[0] != cache_key:
            entries: list[tuple[np.ndarray, list[hull.Sight], hull.Shape]] = []
            self._rgb_spot_cache = (cache_key, entries)
        else:
            entries = cached[1]
        hit_entry = None
        for m_px, sights, sh in entries:
            if m_px[yi, xi]:
                hit_entry = (m_px, sights, sh)
                break
        if hit_entry is None:
            cand = self._outline_at(view, (x, y))
            if cand is None:
                return None, "nothing is outlined there"
            cands, _ = self._more_views([cand], self.cams, "object")
            sh, sights = self._solve_rgb_shape(cands)
            hit_entry = (cand.pixels, sights, sh)
            entries.append(hit_entry)
        _, sights, sh = hit_entry
        if not sh.ok or sh.size is None or sh.top is None or sh.bottom is None or sh.center is None:
            return None, "the object there could not be measured"
        if max(sh.size[:2]) > 0.65:
            return None, "the outline there is larger than an object"
        pt = None
        if len(sights) >= 2:
            pt, _ = hull.surface_along(sights, 0, (x, y), floor=view.table_z, top=sh.top)
        if pt is None:
            pt = _ray_into_box(view.camera, (x, y), sh)
        if pt is None:
            return None, "the pixel's ray misses the measured object"
        dist = float(np.linalg.norm(pt - view.camera.position))
        return Spot(xyz=tuple(round(float(v), 4) for v in pt), cam=view.cam, px=(x, y),
                    source=f"the object outlined there ({len(sights)} view{'s' if len(sights) != 1 else ''})",
                    mm_per_px=round(1000.0 * dist / min(view.camera.fx, view.camera.fy), 1)), ""

    def surface_spot(self, views: dict[str, DepthView], cam: str, xy):
        if isinstance(xy, np.ndarray) and xy.ndim == 2 and xy.shape[1] == 2:
            return [self.surface_spot(views, cam, row) for row in xy]
        if isinstance(xy, (list, tuple)) and len(xy) > 0 and isinstance(xy[0], (list, tuple, np.ndarray)):
            arr = np.asarray(xy, dtype=float)
            if arr.ndim == 2 and arr.shape[1] == 2:
                return [self.surface_spot(views, cam, row) for row in xy]
        if cam not in views:
            raise Refused(f"no {cam} picture now")
        view = views[cam]
        x, y = _pixel(xy, "to_world: xy is a pixel (x, y)")
        match = level_depth(views, cam, (x, y), floor=view.table_z) if len(views) >= 2 else None
        if match is not None and match.point is not None:
            dist = float(np.linalg.norm(match.point - view.camera.position))
            return Spot(xyz=tuple(round(float(v), 4) for v in match.point), cam=cam, px=(x, y),
                        source=f"the same surface in {' and '.join(match.cams)}",
                        mm_per_px=round(1000.0 * dist / min(view.camera.fx, view.camera.fy), 1))
        on_obj, why = self._spot_on_object_rgb(views, view, (x, y))
        if on_obj is not None and "(1 view)" not in on_obj.source:
            return on_obj
        if len(views) >= 2:
            from nativerua.robot.perception.rgb.triangulation import epipolar_feature_spot
            epi = epipolar_feature_spot(views, cam, (x, y), floor=view.table_z)
            if epi is not None and epi.get("point") is not None:
                pt_e = epi["point"]
                dist_e = float(np.linalg.norm(pt_e - view.camera.position))
                return Spot(
                    xyz=tuple(round(float(v), 4) for v in pt_e),
                    cam=cam,
                    px=(x, y),
                    source=f"triangulated feature in {' and '.join(epi['cams'])}",
                    mm_per_px=round(1000.0 * dist_e / min(view.camera.fx, view.camera.fy), 1),
                )
        if on_obj is not None:
            return on_obj
        found = spot(views, cam, (x, y), z=view.table_z, pair=None, check_cam=self.check_cam)
        note = f"depth is disabled (depth=False); {why}: projected onto plane z={view.table_z:.3f} (pass z= or pair= for points at another height)"
        found.warning = note if found.warning is None else f"{note}; {found.warning}"
        return found


    def triangulate(self, observations: list[dict], *, fit_table: bool | list = False) -> dict:
        """Metric multi-view triangulation of explicit corresponding (cam, (x, y)) observations
        (adapted from uni-robot-agent locate(method='triangulate'))."""
        from nativerua.robot.perception.rgb.triangulation import fit_plane, triangulate_cameras
        if not isinstance(observations, (list, tuple)) or not 2 <= len(observations) <= 3:
            raise Refused("triangulate requires 2 or 3 camera observations")
        cams_needed = [self.check_cam(item["camera"]) for item in observations]
        if len(set(cams_needed)) != len(cams_needed):
            raise Refused("triangulate requires distinct cameras")
        views = self.views(cams_needed)
        cameras = [views[c].camera for c in cams_needed]
        pixels = [tuple(item["pixel"]) for item in observations]
        res = triangulate_cameras(cameras, pixels)
        if fit_table and isinstance(fit_table, list) and len(fit_table) >= 3:
            res["table_plane"] = fit_plane(fit_table)
        return res

    def to_world(self, cam: str, xy, *, z=None, pair=None) -> Spot:
        cam = self.check_cam(cam)
        if z is None and pair is None:
            all_views = self.views(self.cams)
            if cam in all_views and not all_views[cam].has_depth:
                return self.surface_spot(all_views, cam, xy)
        need = [cam]
        if pair is not None and isinstance(pair, (tuple, list)) and pair and isinstance(pair[0], str):
            need.append(self.check_cam(pair[0]))
        return spot(self.views(need), cam, xy, z=z, pair=pair, check_cam=self.check_cam)


def spot(views: dict[str, DepthView], cam: str, xy, *, z=None, pair=None, check_cam=lambda c: c):
    """The world point(s) seen at pixel ``xy`` (or N x 2 pixel array) of ``cam``: from the depth image, where the pixel's ray meets
    the plane at height ``z``, or triangulated with the same point in a second camera (``pair``)."""
    if isinstance(xy, np.ndarray) and xy.ndim == 2 and xy.shape[1] == 2:
        return [spot(views, cam, row, z=z, pair=pair, check_cam=check_cam) for row in xy]
    if isinstance(xy, (list, tuple)) and len(xy) > 0 and isinstance(xy[0], (list, tuple, np.ndarray)):
        arr = np.asarray(xy, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return [spot(views, cam, row, z=z, pair=pair, check_cam=check_cam) for row in xy]
    if cam not in views:
        raise Refused(f"no {cam} picture now")
    view = views[cam]
    x, y = _pixel(xy, "to_world: xy is a pixel (x, y)")
    camera = view.camera
    if pair is not None:
        try:
            cam2, xy2 = check_cam(pair[0]), _pixel(pair[1], "")
        except (TypeError, IndexError, Refused):
            raise Refused("to_world(pair=(cam2, (x2, y2))): a pixel of the same point in another camera") from None
        if cam2 == cam:
            raise Refused("to_world(pair=...): the second pixel must be in a different camera")
        if cam2 not in views:
            raise Refused(f"no {cam2} picture now")
        other = views[cam2].camera
        (o1, d1), (o2, d2) = camera.ray((x, y)), other.ray(xy2)
        p, gap, angle = _ray_triangulate(o1, d1, o2, d2)
        source = f"two views ({cam} + {cam2})"
        if (p - o1) @ d1 <= 0 or (p - o2) @ d2 <= 0:
            return Spot(xyz=None, cam=cam, px=(x, y), source=source, gap_mm=round(1000 * gap, 1),
                        angle_deg=round(angle, 1), warning="the rays meet behind a camera: the two pixels are not "
                        "the same point")
        per_px = 1000.0 * max(float(np.linalg.norm(p - o1)) / min(camera.fx, camera.fy),
                              float(np.linalg.norm(p - o2)) / min(other.fx, other.fy)) \
            / max(math.sin(math.radians(angle)), 1e-3)
        warnings = []
        if gap > PAIR_GAP_M:
            warnings.append(f"the rays pass {1000 * gap:.0f} mm apart: the two pixels probably do not show the same "
                            "point")
        if angle < PAIR_MIN_DEG:
            warnings.append(f"the views differ by only {angle:.0f}°: the distance along the rays is uncertain")
        return Spot(xyz=tuple(round(float(v), 4) for v in p), cam=cam, px=(x, y), source=source,
                    gap_mm=round(1000 * gap, 1), angle_deg=round(angle, 1), warning="; ".join(warnings) or None,
                    mm_per_px=round(per_px, 1))
    if z is not None:
        try:
            z = float(z)
        except (TypeError, ValueError):
            raise Refused("to_world(z=...): a height in metres") from None
        if not math.isfinite(z):
            raise Refused("to_world(z=...): a height in metres")
        origin, d = camera.ray((x, y))
        source = f"plane z {z:.3f}"
        t = (z - origin[2]) / d[2] if abs(d[2]) > 1e-6 else -1.0
        if t <= 0:
            return Spot(xyz=None, cam=cam, px=(x, y), source=source,
                        warning="the ray does not meet that plane in front of the camera")
        p = origin + t * d
        elev = math.degrees(math.asin(min(1.0, abs(float(d[2])))))
        warning = (f"the ray grazes the plane ({elev:.0f}°): small picking errors move the point a lot"
                   if elev < GRAZING_DEG else None)
        per_px = 1000.0 * float(np.linalg.norm(p - origin)) / min(camera.fx, camera.fy) / max(abs(float(d[2])), 1e-3)
        return Spot(xyz=tuple(round(float(v), 4) for v in p), cam=cam, px=(x, y), source=source, warning=warning,
                    mm_per_px=round(per_px, 1))
    d = view.depth_at((x, y))
    if d is None:
        return Spot(xyz=None, cam=cam, px=(x, y), source="the depth picture",
                    warning="no depth reading there (off the picture, too far, or only the robot)")
    p = view.back_project(np.array([x]), np.array([y]), np.array([d]))[0]
    h, w = view.robot.shape
    xi, yi = min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1)
    warning = "that pixel shows the robot" if view.robot[yi, xi] else None
    return Spot(xyz=tuple(round(float(v), 4) for v in p), cam=cam, px=(x, y), source="the depth picture",
                warning=warning, mm_per_px=round(1000 * d / min(camera.fx, camera.fy), 2))


@dataclass
class Around:
    """The surface around an object's outlines (see :func:`surroundings`)."""

    level: bool  # it is level (its normal within about 18 degrees of up)
    z: float  # its height under the object's middle (level), else the object's middle height
    flush: bool  # the object's points lie on it (none stands out)
    above: float  # how far (m) the object's points lie above it (the median; level only)


def surroundings(rings: list[np.ndarray], pts: np.ndarray) -> Around | None:
    """The surface around an object's outlines (``rings``: the points of their bands, see
    :meth:`DepthView.ring`): the plane most of the band lies on; None when the band does not lie on
    one surface."""
    rings = [r for r in rings if len(r)]
    if not rings or len(pts) < MIN_PIXELS:
        return None
    ring = np.concatenate(rings)
    if len(ring) < MIN_PIXELS:
        return None
    plane = _plane(ring)
    if plane is None:
        return None
    mid, normal = plane
    if np.mean(np.abs((ring - mid) @ normal) <= FLUSH_M) < SURFACE_SHARE:
        return None
    normal = normal if normal[2] >= 0 else -normal
    off = (pts - mid) @ normal
    flush = bool(np.mean(np.abs(off) <= FLUSH_M) >= FLUSH_SHARE and np.percentile(np.abs(off), 95) < THIN_M)
    centre = np.median(pts, axis=0)
    if normal[2] <= 0.95:
        return Around(level=False, z=float(centre[2]), flush=flush, above=0.0)
    z = float(mid[2] - (normal[:2] @ (centre[:2] - mid[:2])) / normal[2])
    return Around(level=True, z=z, flush=flush, above=float(np.median(off)))


def _plane(points: np.ndarray, tries: int = 200, most: int = 4000) -> tuple[np.ndarray, np.ndarray] | None:
    """(a point on it, its unit normal): the plane through the most ``points`` within FLUSH_M - the
    best of ``tries`` planes through three of them, refitted to those near it. Things standing on a
    surface pull a least-squares plane off it; this one stays on it. The draws are fixed, so the same
    points give the same plane."""
    rng = np.random.default_rng(0)
    probe = points[:: max(1, len(points) // most)]
    a, b, c = (probe[rng.integers(0, len(probe), tries)] for _ in range(3))
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1)
    ok = lengths > 1e-9
    if not np.any(ok):
        return None
    normals, a = normals[ok] / lengths[ok, None], a[ok]
    near = np.abs(probe @ normals.T - np.sum(a * normals, axis=1)) <= FLUSH_M
    best = int(np.argmax(np.count_nonzero(near, axis=0)))
    mid, normal = a[best], normals[best]
    for _ in range(2):
        keep = np.abs((points - mid) @ normal) <= FLUSH_M
        if np.count_nonzero(keep) < MIN_PIXELS:
            return None
        mid = points[keep].mean(axis=0)
        normal = np.linalg.svd(points[keep] - mid, full_matrices=False)[2][2]
    return mid, normal


def _pixel(xy, message: str) -> tuple[float, float]:
    try:
        x, y = float(xy[0]), float(xy[1])
    except (TypeError, ValueError, IndexError):
        raise Refused(message) from None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise Refused(message)
    return x, y


def _middle(group: list[_Candidate]) -> np.ndarray:
    return np.median(np.concatenate([c.points for c in group]), axis=0)


def _frame_ids(masks: dict[str, Mask]) -> dict[str, str]:
    """camera -> the frame its outline was drawn on, for a robot that names its frames."""
    return {cam: mask.frame_id for cam, mask in masks.items() if mask.frame_id}


def _group(cands: list[_Candidate]) -> list[list[_Candidate]]:
    """Outlines of the same object in different cameras, together: best first, one per camera."""
    groups: list[list[_Candidate]] = []
    for c in sorted(cands, key=lambda c: -c.score):
        m = c.middle
        if m is None:
            continue
        home = None
        for g in groups:
            if any(o.view.cam == c.view.cam for o in g):
                continue
            gm = _middle(g)
            limit = max(SAME_M, SAME_SHARE * max(c.span, max(o.span for o in g)))
            if float(np.linalg.norm(gm - m)) <= limit:
                home = g
                break
        if home is None:
            groups.append([c])
        else:
            home.append(c)
    return groups




class RGBView(DepthView):
    """One calibrated RGB camera view at one step (pure RGB, depth is always disabled/empty)."""

    def __init__(self, cam: str, image: np.ndarray, depth: np.ndarray | None = None, camera: Camera = None,
                 robot: np.ndarray = None, step: int = 0, frame_id: str = "", table_z: float = 0.005,
                 table_xy: tuple[tuple[float, float], tuple[float, float]] = ((-0.10, 0.95), (-0.55, 0.55))):
        empty_d = np.zeros(image.shape[:2], dtype=np.float32)
        super().__init__(
            cam=cam, image=image, depth=empty_d, camera=camera, robot=robot,
            step=step, frame_id=frame_id, table_z=table_z, table_xy=table_xy,
        )

    @property
    def has_depth(self) -> bool:
        return False


class RGBScene(DepthScene):
    """Pure-RGB 3D perception scene using only calibrated RGB views + camera (K, T) + support plane."""

    def __init__(self, url: str = "local", *, cams: list[str], check_cam: Callable[[str], str], log=None,
                 client: LocalRGBSegmenter | None = None, closing_yaw: Callable = closing_yaw_robocasa):
        super().__init__(
            url=url, cams=cams, check_cam=check_cam, log=log,
            client=client or LocalRGBSegmenter(), closing_yaw=closing_yaw,
        )


spot_rgb = spot
