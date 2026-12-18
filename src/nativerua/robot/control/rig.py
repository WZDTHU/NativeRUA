# Incorporated from NativeRUA e0190ddb, Apache-2.0; source: nativerua/motion/rig.py.
# Compliance lineage and changes: docs/agent_submission.md.
"""Static physical description of dual-arm X5 tabletop rigs (URDF & public scene geometry).

:data:`ROBODOJO` describes RoboDojo's dual-arm ARX X5 tabletop scene using static mechanical
constants derived from ``assets/X5A.urdf`` and public scene geometry. Other benchmarks build their
own :class:`Rig` (e.g. RoboTwin: :mod:`nativerua.adapters.robotwin.rig`); a rig whose table height
is measured at episode start is constructed via :meth:`Rig.on_table`.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from nativerua.resources import ASSETS_ROOT

ASSETS = ASSETS_ROOT

# Static physical constants of RoboDojo's dual-arm ARX X5 tabletop scene.
ARMS = ("left", "right")

#: Height of the table top (world z, metres); the arm bases stand on it.
TABLE_Z = 0.765
#: Extent of the table top in world x and y (metres).
TABLE_X = (-0.70, 0.70)
TABLE_Y = (-0.60, 0.50)

#: Each arm's base pose on the table: position (m) and heading about world z (rad, +pi/2 facing +y).
ARM_BASES = {
    "left": ((-0.30, -0.45, 0.765), math.pi / 2),
    "right": ((0.30, -0.45, 0.765), math.pi / 2),
}

#: Joint ranges for ARX X5 joint1..joint6 (radians, from X5A.urdf with static margin).
JOINT_RANGES = (
    (-3.1, 3.1),
    (-0.2, 3.1),
    (0.0, 3.1),
    (-1.75, 1.75),
    (-1.52, 1.52),
    (-3.1, 3.1),
)

#: Grasp point along link6's +x axis (between finger pads), and fingertip reach (m).
GRASP_REACH = 0.145
TIP_REACH = 0.158

#: Pure ARX X5 URDF linear gripper span: 2 x 0.044 m finger stroke = 0.088 m.
URDF_OPEN_GAP_M = 0.088


def finger_gap(reading: float, squeezing: bool = True) -> float:
    """Linear ARX X5 URDF finger-pad spacing (m) for normalized gripper opening in [0, 1]."""
    del squeezing
    return max(0.0, min(URDF_OPEN_GAP_M, URDF_OPEN_GAP_M * float(reading)))


#: One RoboDojo control step (25 Hz control / 10 physics substeps).
SECONDS_PER_ACTION = 0.04

DEG = math.pi / 180.0


@dataclass(frozen=True, eq=False)
class GripperModel:
    """Static gripper reading model (0 closed .. 1 open)."""

    #: metres between the finger pads for a reading, while squeezing (True) or not
    gap: Callable[[float, bool], float]
    #: a squeezing gripper reading at most this has closed fully: there is nothing between the pads
    closed: float
    #: static mechanical jam bound: a squeezing reading at or above this indicates blocked fingers
    jammed: float
    #: the reading runs ahead of the fingers while they open (commanded vs achieved)
    leads: bool
    #: the gap between the pads when fully open (m)
    open_gap_m: float


@dataclass(frozen=True, eq=False)
class Rig:
    """Two arms of the X5 family beside (or on) a table. Compared by identity, so it can key caches."""

    name: str
    #: arm name -> (base position (x, y, z), heading about world z in radians)
    bases: dict[str, tuple[tuple[float, float, float], float]]
    #: path to the single-arm URDF
    urdf: Path
    #: arm name -> link name the pose reading reports (link6 for RoboDojo, gripper_base for RoboTwin)
    tips: dict[str, str]
    #: (low, high) joint limits (rad) for joints 1..6
    joint_ranges: tuple[tuple[float, float], ...]
    #: distance (m) along the tip link's +x axis to the grasp point between the finger pads
    grasp_reach: float
    #: distance (m) along the tip link's +x axis to the fingertips
    tip_reach: float
    #: table top z (m) and workspace bounds in world x and y
    table_z: float
    table_x: tuple[float, float]
    table_y: tuple[float, float]
    gripper: GripperModel
    #: wall-clock seconds simulated by one action step
    step_s: float
    #: arm names in action order
    arms: tuple[str, ...] = ARMS

    def on_table(self, z: float, *, x=None, y=None) -> Rig:
        """A copy of this rig with a different table height (and optionally another extent)."""
        return dataclasses.replace(
            self,
            table_z=float(z),
            table_x=tuple(x or self.table_x),
            table_y=tuple(y or self.table_y),
        )


ROBODOJO = Rig(
    name="robodojo",
    bases=dict(ARM_BASES),
    urdf=ASSETS / "X5A.urdf",
    tips={"left": "link6", "right": "link6"},
    joint_ranges=JOINT_RANGES,
    grasp_reach=GRASP_REACH,
    tip_reach=TIP_REACH,
    table_z=TABLE_Z,
    table_x=TABLE_X,
    table_y=TABLE_Y,
    gripper=GripperModel(
        gap=finger_gap,
        closed=0.01,
        jammed=0.90,
        leads=True,
        open_gap_m=URDF_OPEN_GAP_M,
    ),
    step_s=SECONDS_PER_ACTION,
    arms=ARMS,
)
