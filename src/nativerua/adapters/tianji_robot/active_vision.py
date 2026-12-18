"""Pure deterministic Active-Vision & Calibrated Epipolar primitives (ZERO external detectors).

Zero neural networks, zero SAM/YOLO/GroundingDINO, zero OpenCV dependency (pure NumPy + PIL):
  1. `render_visual_grid` / `render_visual_grid_png`:
       CPT-compatible 80 px major / 40 px minor calibrated pixel grid with 4-border labels.
  2. `render_crop_zoom`:
       Active Zoom-in crop from raw RGB upsampled cleanly with fine coordinate grid labelled
       directly in ORIGINAL full-frame `(u, v)` pixels (zero mental coordinate conversion).
  3. `render_epipolar_guide`:
       Projects the calibrated Brown-Conrady 3D ray from `(src_cam, src_uv)` through the tabletop
       workspace onto `dst_cam`, drawing a high-contrast cyan epipolar curve with `(u, v)` ticks
       (plus optional tight crop around the visible epipolar corridor).
  4. `render_reprojection_check`:
       Projects a host-signed 3D `PointEstimate` onto a camera view with a verification crosshair.
"""

from __future__ import annotations

import io
import math
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scene_geometry import pixel_to_ray, project_point
from .schema import CameraCalibration

MAJOR_STEP_PX = 80
MINOR_STEP_PX = 40
MAJOR_COLOR = (255, 255, 0)     # Yellow (matches CPT visual-grid convention)
MINOR_COLOR = (255, 255, 160)   # Subtle pale yellow minor grid
LABEL_COLOR = (255, 255, 255)
EPIPOLAR_COLOR = (0, 245, 255)  # High-contrast cyan epipolar curve
CHECK_COLOR = (50, 255, 90)     # Bright green 3D reprojection verification mark
_FONT = ImageFont.load_default()


def _encode_pil_png(img: Image.Image, *, compress_level: int = 2) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def encode_png(rgb: np.ndarray, *, compress_level: int = 2) -> bytes:
    """Encode an HxWx3 uint8 RGB numpy array to PNG bytes."""
    arr = np.asarray(rgb, dtype=np.uint8)
    return _encode_pil_png(Image.fromarray(arr, mode="RGB"), compress_level=compress_level)


def decode_png(data: bytes) -> np.ndarray:
    """Decode PNG/JPEG bytes into an HxWx3 uint8 RGB numpy array."""
    with Image.open(io.BytesIO(data)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _draw_label(
    draw: ImageDraw.ImageDraw,
    w: int,
    h: int,
    text: str,
    xy: tuple[int, int],
    *,
    fg: tuple[int, int, int] = LABEL_COLOR,
    bg: tuple[int, int, int] = (0, 0, 0),
) -> None:
    x, y = xy
    bbox = draw.textbbox((0, 0), text, font=_FONT)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = int(min(max(1, x), max(1, w - tw - 3)))
    y = int(min(max(1, y), max(1, h - th - 3)))
    draw.rectangle((x - 1, y - 1, x + tw + 1, y + th + 1), fill=bg)
    draw.text((x, y), text, fill=fg, font=_FONT)


def render_visual_grid(
    rgb: np.ndarray,
    *,
    major_step: int = MAJOR_STEP_PX,
    minor_step: int = MINOR_STEP_PX,
    major_alpha: float = 0.34,
    minor_alpha: float = 0.14,
) -> np.ndarray:
    """Return RGB uint8 (H, W, 3) with CPT-compatible calibrated pixel Visual-Grid overlay."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError(f"Expected uint8 (H, W, 3) RGB array, got shape={rgb.shape} dtype={rgb.dtype}")
    h, w = rgb.shape[:2]
    arr = rgb.astype(np.float32, copy=True)

    if minor_step > 0 and minor_alpha > 0.0:
        mc = np.array(MINOR_COLOR, dtype=np.float32)
        for x in range(minor_step, w, minor_step):
            if major_step > 0 and x % major_step == 0:
                continue
            arr[:, x, :] = arr[:, x, :] * (1.0 - minor_alpha) + mc * minor_alpha
        for y in range(minor_step, h, minor_step):
            if major_step > 0 and y % major_step == 0:
                continue
            arr[y, :, :] = arr[y, :, :] * (1.0 - minor_alpha) + mc * minor_alpha

    xs = list(range(major_step, w, major_step)) if major_step > 0 else []
    ys = list(range(major_step, h, major_step)) if major_step > 0 else []
    jc = np.array(MAJOR_COLOR, dtype=np.float32)
    for x in xs:
        arr[:, x, :] = arr[:, x, :] * (1.0 - major_alpha) + jc * major_alpha
    for y in ys:
        arr[y, :, :] = arr[y, :, :] * (1.0 - major_alpha) + jc * major_alpha

    out = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    pil = Image.fromarray(out, mode="RGB")
    draw = ImageDraw.Draw(pil)

    for x in range(minor_step, w, minor_step):
        if major_step <= 0 or x % major_step != 0:
            draw.line((x, 0, x, 5), fill=MAJOR_COLOR, width=1)
            draw.line((x, h - 6, x, h - 1), fill=MAJOR_COLOR, width=1)
    for y in range(minor_step, h, minor_step):
        if major_step <= 0 or y % major_step != 0:
            draw.line((0, y, 5, y), fill=MAJOR_COLOR, width=1)
            draw.line((w - 6, y, w - 1, y), fill=MAJOR_COLOR, width=1)

    for x in xs:
        _draw_label(draw, w, h, str(x), (x + 2, 1))
        _draw_label(draw, w, h, str(x), (x + 2, h - 12))
    for y in ys:
        _draw_label(draw, w, h, str(y), (2, y + 2))
        _draw_label(draw, w, h, str(y), (w - 22, y + 2))

    return np.asarray(pil, dtype=np.uint8)


def render_visual_grid_png(rgb: np.ndarray, *, compress_level: int = 2) -> bytes:
    """Render calibrated Visual-Grid overlay and return PNG bytes."""
    gridded = render_visual_grid(rgb)
    return _encode_pil_png(Image.fromarray(gridded, mode="RGB"), compress_level=compress_level)


def _choose_zoom_grid_step(span_px: int) -> int:
    if span_px <= 60:
        return 10
    if span_px <= 150:
        return 20
    if span_px <= 280:
        return 40
    return 80


def render_crop_zoom(
    rgb: np.ndarray,
    *,
    box_xyxy: Sequence[float] | None = None,
    center_uv: Sequence[float] | None = None,
    radius_px: int = 80,
    target_max_side: int = 448,
    overlay_points_orig: Sequence[tuple[float, float, str]] | None = None,
    overlay_polyline_orig: Sequence[tuple[float, float]] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Crop an ROI from raw RGB, upsample cleanly, and draw a fine ORIGINAL-pixel coordinate grid.

    Every coordinate label printed on the zoomed border is in ORIGINAL full-frame `(u, v)` pixels,
    so the VLM reads sub-pixel landmark coordinates directly without any affine math.
    """
    h, w = rgb.shape[:2]
    if box_xyxy is not None:
        if len(box_xyxy) != 4:
            raise ValueError("box_xyxy must have 4 elements [x0, y0, x1, y1]")
        x0, y0, x1, y1 = (int(round(float(v))) for v in box_xyxy)
        if x0 > x1:
            x0, x1 = x1, x0
        if y0 > y1:
            y0, y1 = y1, y0
    elif center_uv is not None:
        if len(center_uv) != 2:
            raise ValueError("center_uv must have 2 elements (u, v)")
        cx, cy = float(center_uv[0]), float(center_uv[1])
        r = max(16, min(320, int(radius_px)))
        x0, x1 = int(round(cx - r)), int(round(cx + r))
        y0, y1 = int(round(cy - r)), int(round(cy + r))
    else:
        raise ValueError("render_crop_zoom requires box_xyxy or center_uv")

    # Clamp ROI cleanly while enforcing a minimum 24x24 crop
    x0 = max(0, min(w - 24, x0))
    y0 = max(0, min(h - 24, y0))
    x1 = max(x0 + 24, min(w, x1))
    y1 = max(y0 + 24, min(h, y1))

    cw, ch = x1 - x0, y1 - y0
    scale = float(target_max_side) / float(max(cw, ch))
    scale = max(1.0, min(8.0, scale))
    out_w = max(64, int(round(cw * scale)))
    out_h = max(64, int(round(ch * scale)))

    crop = Image.fromarray(rgb[y0:y1, x0:x1], mode="RGB")
    zoomed = crop.resize((out_w, out_h), resample=Image.BICUBIC)
    arr = np.asarray(zoomed, dtype=np.float32)

    step = _choose_zoom_grid_step(max(cw, ch))
    minor = max(5, step // 2)
    jc = np.array(MAJOR_COLOR, dtype=np.float32)
    mc = np.array(MINOR_COLOR, dtype=np.float32)

    def _to_zoom_x(u_orig: float) -> int:
        return int(round((u_orig - x0) * (out_w / float(cw))))

    def _to_zoom_y(v_orig: float) -> int:
        return int(round((v_orig - y0) * (out_h / float(ch))))

    # Subtle minor lines
    u_start_m = ((x0 + minor - 1) // minor) * minor
    for u_o in range(u_start_m, x1, minor):
        if u_o % step == 0:
            continue
        zx = _to_zoom_x(u_o)
        if 0 <= zx < out_w:
            arr[:, zx, :] = arr[:, zx, :] * 0.85 + mc * 0.15
    v_start_m = ((y0 + minor - 1) // minor) * minor
    for v_o in range(v_start_m, y1, minor):
        if v_o % step == 0:
            continue
        zy = _to_zoom_y(v_o)
        if 0 <= zy < out_h:
            arr[zy, :, :] = arr[zy, :, :] * 0.85 + mc * 0.15

    # Major grid lines labelled in ORIGINAL full-frame coordinates
    u_start = ((x0 + step - 1) // step) * step
    v_start = ((y0 + step - 1) // step) * step
    u_ticks = list(range(u_start, x1, step))
    v_ticks = list(range(v_start, y1, step))
    for u_o in u_ticks:
        zx = _to_zoom_x(u_o)
        if 0 <= zx < out_w:
            arr[:, zx, :] = arr[:, zx, :] * 0.62 + jc * 0.38
    for v_o in v_ticks:
        zy = _to_zoom_y(v_o)
        if 0 <= zy < out_h:
            arr[zy, :, :] = arr[zy, :, :] * 0.62 + jc * 0.38

    pil = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil)

    # Optional epipolar polyline drawn in zoomed space
    if overlay_polyline_orig and len(overlay_polyline_orig) >= 2:
        z_pts = [(_to_zoom_x(u), _to_zoom_y(v)) for u, v in overlay_polyline_orig]
        draw.line(z_pts, fill=(0, 0, 0), width=4)
        draw.line(z_pts, fill=EPIPOLAR_COLOR, width=2)

    # Optional annotated points in zoomed space
    if overlay_points_orig:
        for u_o, v_o, lbl in overlay_points_orig:
            zx, zy = _to_zoom_x(u_o), _to_zoom_y(v_o)
            if 0 <= zx < out_w and 0 <= zy < out_h:
                draw.ellipse((zx - 4, zy - 4, zx + 4, zy + 4), fill=EPIPOLAR_COLOR, outline=(0, 0, 0))
                if lbl:
                    _draw_label(draw, out_w, out_h, lbl, (zx + 6, zy - 10), fg=EPIPOLAR_COLOR)

    for u_o in u_ticks:
        zx = _to_zoom_x(u_o)
        _draw_label(draw, out_w, out_h, str(u_o), (zx + 2, 1))
        _draw_label(draw, out_w, out_h, str(u_o), (zx + 2, out_h - 12))
    for v_o in v_ticks:
        zy = _to_zoom_y(v_o)
        _draw_label(draw, out_w, out_h, str(v_o), (2, zy + 2))
        _draw_label(draw, out_w, out_h, str(v_o), (out_w - 26, zy + 2))

    meta = {
        "orig_box_xyxy": [x0, y0, x1, y1],
        "orig_size_wh": [w, h],
        "zoom_size_wh": [out_w, out_h],
        "grid_step_orig_px": step,
        "coordinate_frame": "original_full_image_uv",
    }
    return _encode_pil_png(pil), meta


def trace_epipolar_curve(
    src_calib: CameraCalibration,
    src_uv: tuple[float, float],
    dst_calib: CameraCalibration,
    *,
    t_min_m: float = 0.12,
    t_max_m: float = 1.60,
    z_bounds_m: tuple[float, float] = (0.50, 1.15),
    workspace_xy_m: tuple[tuple[float, float], tuple[float, float]] = ((0.10, 1.00), (-0.65, 0.65)),
    n_samples: int = 160,
) -> list[dict[str, float]]:
    """Trace the calibrated 3D ray from `(src_calib, src_uv)` and project onto `dst_calib`.

    Returns visible in-bounds samples `[{"u": ..., "v": ..., "t_m": ..., "z_base_m": ...}, ...]`.
    """
    origin, direction = pixel_to_ray(src_calib, src_uv)
    ts = np.linspace(float(t_min_m), float(t_max_m), max(20, int(n_samples)))
    pts: list[dict[str, float]] = []
    (x_lo, x_hi), (y_lo, y_hi) = workspace_xy_m
    z_lo, z_hi = z_bounds_m

    for t in ts:
        p = origin + float(t) * direction
        if not (x_lo <= p[0] <= x_hi and y_lo <= p[1] <= y_hi and z_lo <= p[2] <= z_hi):
            continue
        proj = project_point(dst_calib, p)
        if proj is None:
            continue
        u, v, z_cam = proj
        if z_cam <= 0.05:
            continue
        if 0.0 <= u < float(dst_calib.width) and 0.0 <= v < float(dst_calib.height):
            pts.append(
                {
                    "u": round(float(u), 2),
                    "v": round(float(v), 2),
                    "t_m": round(float(t), 4),
                    "z_base_m": round(float(p[2]), 4),
                }
            )
    return pts


def render_epipolar_guide(
    src_calib: CameraCalibration,
    src_uv: tuple[float, float],
    dst_calib: CameraCalibration,
    dst_rgb: np.ndarray,
    *,
    zoom_crop: bool = True,
    pad_px: int = 56,
) -> tuple[bytes, dict[str, Any]]:
    """Draw the calibrated epipolar corridor of `(src_cam, src_uv)` onto `dst_rgb` (ZERO external models).

    If `zoom_crop=True` and the visible epipolar segment is compact, returns a zoomed high-res view
    along the corridor labelled in ORIGINAL full-frame `(u, v)` coordinates so the VLM can pick the
    exact 1D correspondence along the cyan epipolar curve at ~1-2 px accuracy.
    """
    samples = trace_epipolar_curve(src_calib, src_uv, dst_calib)
    if len(samples) < 2:
        # Return full gridded image with explicit note so caller knows ray doesn't intersect dst FOV
        return render_visual_grid_png(dst_rgb), {
            "dst_camera": dst_calib.camera_id,
            "src_camera": src_calib.camera_id,
            "src_uv": [round(float(src_uv[0]), 2), round(float(src_uv[1]), 2)],
            "visible": False,
            "num_samples": len(samples),
            "note": "epipolar_ray_outside_destination_fov_or_workspace",
        }

    poly = [(s["u"], s["v"]) for s in samples]
    # Pick 4 evenly spaced labelled ticks along the curve
    tick_indices = sorted(set(int(round(i)) for i in np.linspace(0, len(samples) - 1, min(4, len(samples)))))
    tick_pts = [
        (samples[idx]["u"], samples[idx]["v"], f"({int(round(samples[idx]['u']))},{int(round(samples[idx]['v']))})")
        for idx in tick_indices
    ]

    us = [p[0] for p in poly]
    vs = [p[1] for p in poly]
    span_u = max(us) - min(us)
    span_v = max(vs) - min(vs)

    if zoom_crop and max(span_u, span_v) < 0.72 * max(dst_calib.width, dst_calib.height):
        box = [min(us) - pad_px, min(vs) - pad_px, max(us) + pad_px, max(vs) + pad_px]
        png, zoom_meta = render_crop_zoom(
            dst_rgb,
            box_xyxy=box,
            overlay_points_orig=tick_pts,
            overlay_polyline_orig=poly,
        )
        return png, {
            "dst_camera": dst_calib.camera_id,
            "src_camera": src_calib.camera_id,
            "src_uv": [round(float(src_uv[0]), 2), round(float(src_uv[1]), 2)],
            "visible": True,
            "zoomed": True,
            "endpoints_uv": [[samples[0]["u"], samples[0]["v"]], [samples[-1]["u"], samples[-1]["v"]]],
            "tick_uvs": [[round(p[0], 1), round(p[1], 1)] for p in tick_pts],
            **zoom_meta,
        }

    # Full-frame gridded image with cyan epipolar curve overlaid
    gridded = render_visual_grid(dst_rgb)
    pil = Image.fromarray(gridded, mode="RGB")
    draw = ImageDraw.Draw(pil)
    h, w = dst_rgb.shape[:2]
    i_poly = [(int(round(u)), int(round(v))) for u, v in poly]
    draw.line(i_poly, fill=(0, 0, 0), width=4)
    draw.line(i_poly, fill=EPIPOLAR_COLOR, width=2)
    for u_o, v_o, lbl in tick_pts:
        iu, iv = int(round(u_o)), int(round(v_o))
        draw.ellipse((iu - 4, iv - 4, iu + 4, iv + 4), fill=EPIPOLAR_COLOR, outline=(0, 0, 0))
        _draw_label(draw, w, h, lbl, (iu + 6, iv - 10), fg=EPIPOLAR_COLOR)

    return _encode_pil_png(pil), {
        "dst_camera": dst_calib.camera_id,
        "src_camera": src_calib.camera_id,
        "src_uv": [round(float(src_uv[0]), 2), round(float(src_uv[1]), 2)],
        "visible": True,
        "zoomed": False,
        "endpoints_uv": [[samples[0]["u"], samples[0]["v"]], [samples[-1]["u"], samples[-1]["v"]]],
        "tick_uvs": [[round(p[0], 1), round(p[1], 1)] for p in tick_pts],
        "coordinate_frame": "original_full_image_uv",
    }


def render_reprojection_check(
    calib: CameraCalibration,
    rgb: np.ndarray,
    xyz_m: Sequence[float],
    *,
    label: str = "",
    zoom_radius_px: int = 80,
) -> tuple[bytes, dict[str, Any]]:
    """Project a 3D point onto a camera and return a zoomed verification view with green crosshair."""
    proj = project_point(calib, xyz_m)
    if proj is None:
        return render_visual_grid_png(rgb), {"camera": calib.camera_id, "visible": False, "reason": "behind_camera"}
    u, v, z_cam = proj
    visible = (0.0 <= u < calib.width) and (0.0 <= v < calib.height) and (z_cam > 0.05)
    if not visible:
        return render_visual_grid_png(rgb), {
            "camera": calib.camera_id,
            "visible": False,
            "uv": [round(float(u), 2), round(float(v), 2)],
            "reason": "outside_fov",
        }
    tag = label or f"3D({u:.0f},{v:.0f})"
    png, meta = render_crop_zoom(
        rgb,
        center_uv=(u, v),
        radius_px=zoom_radius_px,
        overlay_points_orig=[(u, v, tag)],
    )
    meta.update({"camera": calib.camera_id, "visible": True, "uv": [round(float(u), 2), round(float(v), 2)]})
    return png, meta
