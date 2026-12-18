"""Pure-RGB + Camera Calibration (K, T) 3D perception package (lazy exports)."""

from __future__ import annotations

import importlib

_LAZY = {
    "hull": ("nativerua.robot.perception.rgb.hull", None),
    "depth": ("nativerua.robot.perception.rgb.level_depth", None),
    "matching": ("nativerua.robot.perception.rgb.matching", None),
    "scene": ("nativerua.robot.perception.rgb.scene", None),
    "segmenter": ("nativerua.robot.perception.rgb.segmenter", None),
    "triangulation": ("nativerua.robot.perception.rgb.triangulation", None),
    "Depth": ("nativerua.robot.perception.rgb.level_depth", "Depth"),
    "level_depth": ("nativerua.robot.perception.rgb.level_depth", "level_depth"),
    "Candidate": ("nativerua.robot.perception.rgb.matching", "Candidate"),
    "Matcher": ("nativerua.robot.perception.rgb.matching", "Matcher"),
    "choose": ("nativerua.robot.perception.rgb.matching", "choose"),
    "colour_gap": ("nativerua.robot.perception.rgb.matching", "colour_gap"),
    "colour_of": ("nativerua.robot.perception.rgb.matching", "colour_of"),
    "iou": ("nativerua.robot.perception.rgb.matching", "iou"),
    "middle_pixel": ("nativerua.robot.perception.rgb.matching", "middle_pixel"),
    "parts": ("nativerua.robot.perception.rgb.matching", "parts"),
    "seed_points": ("nativerua.robot.perception.rgb.matching", "seed_points"),
    "RGBScene": ("nativerua.robot.perception.rgb.scene", "RGBScene"),
    "RGBView": ("nativerua.robot.perception.rgb.scene", "RGBView"),
    "Scene": ("nativerua.robot.perception.rgb.scene", "Scene"),
    "View": ("nativerua.robot.perception.rgb.scene", "View"),
    "closing_yaw_robocasa": ("nativerua.robot.perception.rgb.scene", "closing_yaw_robocasa"),
    "solid_points": ("nativerua.robot.perception.rgb.scene", "solid_points"),
    "spot": ("nativerua.robot.perception.rgb.scene", "spot"),
    "spot_rgb": ("nativerua.robot.perception.rgb.scene", "spot_rgb"),
    "LocalGeometricSegmenter": ("nativerua.robot.perception.rgb.segmenter", "LocalGeometricSegmenter"),
    "LocalRGBSegmenter": ("nativerua.robot.perception.rgb.segmenter", "LocalRGBSegmenter"),
    "Segment": ("nativerua.robot.perception.rgb.segmenter", "Segment"),
    "SegmentationError": ("nativerua.robot.perception.rgb.segmenter", "SegmentationError"),
    "SegmentationUnavailable": ("nativerua.robot.perception.rgb.segmenter", "SegmentationUnavailable"),
    "image_id": ("nativerua.robot.perception.rgb.segmenter", "image_id"),
    "MAX_REPROJECTION_ERROR_PX": ("nativerua.robot.perception.rgb.triangulation", "MAX_REPROJECTION_ERROR_PX"),
    "MIN_RAY_ANGLE_DEG": ("nativerua.robot.perception.rgb.triangulation", "MIN_RAY_ANGLE_DEG"),
    "epipolar_feature_spot": ("nativerua.robot.perception.rgb.triangulation", "epipolar_feature_spot"),
    "fit_plane": ("nativerua.robot.perception.rgb.triangulation", "fit_plane"),
    "triangulate": ("nativerua.robot.perception.rgb.triangulation", "triangulate"),
    "triangulate_cameras": ("nativerua.robot.perception.rgb.triangulation", "triangulate_cameras"),
    "triangulate_shape": ("nativerua.robot.perception.rgb.triangulation", "triangulate_shape"),
    "triangulate_sights": ("nativerua.robot.perception.rgb.triangulation", "triangulate_sights"),
}


def __getattr__(name: str):
    spec = _LAZY.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = importlib.import_module(mod_name)
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value
    return value


__all__ = sorted(_LAZY)
