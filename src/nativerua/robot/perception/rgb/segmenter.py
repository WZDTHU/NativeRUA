"""Pure-RGB calibrated local geometric and colorimetric segmenter for NativeRUA."""
from __future__ import annotations

import math
import re
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from dataclasses import dataclass
import hashlib


class SegmentationError(RuntimeError):
    """Local geometric segmentation failed or refused a request."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class SegmentationUnavailable(SegmentationError):
    """Local segmentation is unavailable."""




@dataclass(eq=False)
class Segment:
    mask: np.ndarray  # bool, H x W
    score: float
    box: tuple[int, int, int, int]  # x0, y0, x1, y1, inclusive pixels
    area: int = 0  # pixels in the mask

    @property
    def center(self) -> tuple[float, float]:
        """Mean (x, y) of the mask's pixels."""
        ys, xs = np.nonzero(self.mask)
        return float(xs.mean()), float(ys.mean())


def image_id(rgb: np.ndarray) -> str:
    """Deterministic SHA-256 digest of an H x W x 3 uint8 RGB picture."""
    h, w = rgb.shape[:2]
    digest = hashlib.sha256(b"%dx%d:" % (h, w))
    digest.update(memoryview(np.ascontiguousarray(rgb)).cast("B"))
    return digest.hexdigest()


def _box_of(pixels: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(pixels)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


COLOR_ALIASES: dict[str, str] = {
    "red": "red", "crimson": "red", "scarlet": "red", "maroon": "red", "burgundy": "red",
    "turquoise": "turquoise", "cyan": "turquoise", "teal": "turquoise", "aqua": "turquoise", "mint": "turquoise",
    "violet": "violet", "purple": "violet", "magenta": "violet", "lavender": "violet", "lilac": "violet", "plum": "violet",
    "blue": "blue", "navy": "blue", "azure": "blue", "cobalt": "blue", "indigo": "blue",
    "green": "green", "lime": "green", "olive": "green", "emerald": "green",
    "yellow": "yellow", "gold": "yellow", "amber": "yellow", "mustard": "yellow", "lemon": "yellow",
    "orange": "orange", "coral": "orange", "peach": "peach", "tangerine": "orange",
    "pink": "pink", "rose": "pink", "salmon": "pink",
    "white": "white", "ivory": "white", "cream": "white",
    "black": "black", "charcoal": "black", "ebony": "black", "dark": "black",
    "brown": "brown", "tan": "brown", "beige": "brown", "coffee": "brown", "chocolate": "brown", "wood": "brown", "wooden": "brown", "khaki": "brown",
    "grey": "grey", "gray": "grey", "silver": "grey", "metallic": "grey",
}


def _parse_query(text: str | None) -> tuple[list[str], set[str]]:
    if not text:
        return [], set()
    words = re.findall(r"[a-z0-9]+", text.lower())
    colors: list[str] = []
    for w in words:
        c = COLOR_ALIASES.get(w)
        if c and c not in colors:
            colors.append(c)
    return colors, set(words)


def _workspace_mask(shape: tuple[int, int], view: Any | None) -> tuple[np.ndarray, np.ndarray]:
    h, w = shape
    rmask = np.zeros((h, w), dtype=bool)
    if view is not None and getattr(view, "robot", None) is not None:
        raw_r = np.asarray(view.robot, dtype=bool)
        if raw_r.shape == (h, w):
            rmask = cv2.dilate(raw_r.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            held = getattr(view, "_held", None)
            if isinstance(held, np.ndarray) and held.shape == (h, w):
                rmask = rmask | held

    ws = np.ones((h, w), dtype=bool)
    cam_name = getattr(view, "cam", "head") if view is not None else "head"
    cam = getattr(view, "camera", None) if view is not None else None
    depth_map = getattr(view, "depth", None) if view is not None else None
    has_valid_depth = False
    if depth_map is not None:
        try:
            d = np.asarray(depth_map, dtype=float)
            if d.shape == (h, w) and np.any(np.isfinite(d) & (d > 0.02)):
                has_valid_depth = True
                ws = np.isfinite(d) & (d > 0.02) & (d < 2.2)
                if hasattr(view, "back_project"):
                    ys, xs = np.mgrid[0:h, 0:w]
                    pts = view.back_project(xs.reshape(-1).astype(float), ys.reshape(-1).astype(float), np.where(ws, d, 1.0).reshape(-1)).reshape(h, w, 3)
                    ws = ws & (pts[:, :, 0] >= -0.25) & (pts[:, :, 0] <= 1.15) & (pts[:, :, 1] >= -0.65) & (pts[:, :, 1] <= 0.65) & (pts[:, :, 2] >= -0.15) & (pts[:, :, 2] <= 0.65)
        except Exception:
            pass
    if not has_valid_depth and cam is not None and hasattr(cam, "project") and hasattr(cam, "pose"):
        try:
            table_xy = getattr(view, "table_xy", None)
            table_z = getattr(view, "table_z", None)
            if table_xy is not None and table_z is not None and (float(table_xy[0][1]) - float(table_xy[0][0])) <= 2.0:
                (tx0, tx1), (ty0, ty1) = table_xy
                xs = np.linspace(float(tx0), float(tx1), 9)
                ys = np.linspace(float(ty0), float(ty1), 9)
                zs = np.linspace(float(table_z) - 0.05, float(table_z) + 0.45, 5)
            elif table_xy is None:
                xs = np.linspace(-0.34, 0.34, 9)
                ys = np.linspace(-0.275, 0.14, 9)
                zs = np.linspace(0.765, 0.94, 5)
            grid = np.array([[x, y, z] for x in xs for y in ys for z in zs], dtype=float) if (table_xy is None or (float(table_xy[0][1]) - float(table_xy[0][0])) <= 2.0) else np.zeros((0, 3))
            px, depth = cam.project(grid)
            ahead = (depth > 0.04) & (px[:, 0] >= -200) & (px[:, 0] <= w + 200) & (px[:, 1] >= -200) & (px[:, 1] <= h + 200)
            if np.count_nonzero(ahead) >= 6:
                pts = np.clip(px[ahead], [-10, -10], [w + 10, h + 10]).astype(np.float32)
                hull_pts = cv2.convexHull(pts).astype(np.int32)
                poly = np.zeros((h, w), dtype=np.uint8)
                cv2.fillConvexPoly(poly, hull_pts, 1)
                ws = poly > 0
        except Exception:
            pass
    if cam_name == "head" and h >= 240 and w >= 320:
        trap = np.zeros((h, w), dtype=np.uint8)
        pts = np.array([
            [int(0.03 * w), int(0.18 * h)],
            [int(0.97 * w), int(0.18 * h)],
            [int(0.97 * w), int(0.79 * h)],
            [int(0.03 * w), int(0.79 * h)],
        ], dtype=np.int32)
        cv2.fillConvexPoly(trap, pts, 1)
        ws = ws & (trap > 0)
        if not np.any(rmask):
            ws[int(0.55 * h):, :int(0.26 * w)] = False
            ws[int(0.55 * h):, int(0.74 * w):] = False
    return ws & (~rmask), rmask


def _background_lab(lab: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
    h, w = lab.shape[:2]
    vals = lab[valid] if np.count_nonzero(valid) >= 100 else lab.reshape(-1, 3)
    med_l, med_a, med_b = (float(v) for v in np.median(vals, axis=0))
    clean = lab.copy()
    if np.count_nonzero(~valid) > 0:
        clean[~valid] = (med_l, med_a, med_b)
    sw, sh = max(16, w // 10), max(12, h // 10)
    small = cv2.resize(clean, (sw, sh), interpolation=cv2.INTER_AREA)
    ksize = 15 if min(sw, sh) >= 15 else (min(sw, sh) | 1)
    bg_small = cv2.medianBlur(small.astype(np.uint8), ksize).astype(np.float32)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return bg, (med_l, med_a, med_b)


def _color_band_mask(
    color: str,
    rgb: np.ndarray,
    hsv: np.ndarray,
    lab: np.ndarray,
    bg: np.ndarray,
    med_lab: tuple[float, float, float],
    valid: np.ndarray,
) -> np.ndarray:
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    dl = L - bg[:, :, 0]
    da = A - bg[:, :, 1]
    db = B - bg[:, :, 2]
    dab = np.hypot(da, db)
    med_dab = np.hypot(A - med_lab[1], B - med_lab[2])
    R, G, Bl = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)

    if color == "red":
        m = (((H >= 165) | (H <= 6)) & (S >= 105) & (V >= 50) & (R - G >= 50)) & valid
    elif color == "turquoise":
        m = ((H >= 80) & (H <= 104) & (S >= 60) & (V >= 55) & (med_dab >= 18.0) & (G - R >= 25) & (Bl - R >= 20)) & valid
    elif color == "violet":
        m = ((((H >= 118) & (H <= 165) & (S >= 28) & (V >= 55))
              | ((B - med_lab[2] <= -10.0) & (A - med_lab[1] >= 0.0) & (med_dab >= 16.0)))
             & (Bl - G >= 12)) & valid
    elif color == "blue":
        m = ((H >= 100) & (H <= 130) & (S >= 65) & (V >= 45) & (Bl - R >= 30)) & valid
    elif color == "green":
        m = ((H >= 36) & (H <= 80) & (S >= 50) & (V >= 40) & (G - R >= 20)) & valid
    elif color == "yellow":
        m = ((((H >= 18) & (H <= 35) & (S >= 75) & (V >= 90) & (med_dab >= 16.0))
              | ((H >= 20) & (H <= 36) & (S >= 48) & (V >= 220) & (np.abs(R - G) <= 12) & (G - Bl >= 45) & (med_dab >= 16.0)))
             & valid)
    elif color == "orange":
        m = ((H >= 6) & (H <= 18) & (S >= 145) & (V >= 100) & (med_dab >= 20.0)) & valid
    elif color == "pink":
        m = (((H >= 145) | (H <= 9)) & (S >= 35) & (S <= 165) & (V >= 140) & (A - med_lab[1] >= 12.0)) & valid
    elif color == "white":
        m = (((S <= 36) & (V >= 182) & ((dl >= 28.0) | (L - med_lab[0] >= 28.0)) & (np.abs(Bl - G) <= 18) & (np.abs(R - G) <= 18))
             | ((S <= 62) & (V >= 205) & (dl >= 65.0) & (R >= G) & (G >= Bl))) & valid
    elif color == "black":
        m = ((V >= 12) & (V <= 62) & (S <= 55) & ((dl <= -45.0) | (L - med_lab[0] <= -45.0)) & (np.abs(R - Bl) <= 15)) & valid
    elif color == "brown":
        m = (((H <= 15) & (A >= 131.5) & (A <= 144.0) & (B <= 144.0) & (V >= 30) & (V <= 170) & (S >= 22) & (S <= 108)
              & (R - Bl >= 12) & (R - G >= 11) & (R - G <= 44) & (med_dab >= 9.0) & ((da <= -3.5) | (dl <= -14.0)))
             | ((dl <= -40.0) & (H <= 15) & (A >= 131.5) & (A <= 144.0) & (B <= 144.0) & (V >= 32) & (V <= 90) & (S <= 110)
                & (R - Bl >= 10) & (R - G >= 10))) & valid
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)) > 0
        m = binary_fill_holes(m) & valid
        return m
    elif color == "grey":
        m = ((S <= 35) & (V >= 65) & (V <= 180) & (np.abs(dl) >= 18.0) & (np.abs(R - Bl) <= 12)) & valid
    else:
        m = ((dab >= 15.0) | (dl >= 32.0) | (dl <= -40.0)) & valid

    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    m = binary_fill_holes(m) & valid
    return m


class LocalGeometricSegmenter:
    """Drop-in replacement for LocalSegmenter when running without an external segmenter service."""

    accepts_view = True

    def __init__(self) -> None:
        pass

    def health(self) -> dict[str, Any]:
        return {"ok": True, "mode": "local_geometric"}

    def close(self) -> None:
        pass

    def _extract_components(
        self,
        mask: np.ndarray,
        min_area: int = 45,
        max_share: float = 0.35,
    ) -> list[tuple[np.ndarray, tuple[int, int, int, int], int]]:
        h, w = mask.shape
        max_area = int(max_share * h * w)
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        out: list[tuple[np.ndarray, tuple[int, int, int, int], int]] = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            x0, y0, bw, bh = (int(stats[i, k]) for k in range(4))
            if bh < 10 or bw < 8:
                continue
            comp = labels == i
            comp_filled = binary_fill_holes(comp)
            area_filled = int(np.count_nonzero(comp_filled))
            if area_filled <= max_area:
                comp = comp_filled
                area = area_filled
            out.append((comp, (x0, y0, x0 + bw - 1, y0 + bh - 1), area))
        return out

    def _score_candidate(
        self,
        comp: np.ndarray,
        box: tuple[int, int, int, int],
        area: int,
        words: set[str],
        cam_name: str,
        has_color: bool,
        cname: str,
    ) -> float:
        x0, y0, x1, y1 = box
        bw = max(1, x1 - x0 + 1)
        bh = max(1, y1 - y0 + 1)
        aspect = bh / float(bw)
        extent = area / float(bw * bh)
        max_good_area = 9000 if cam_name == "head" else 36000
        size_score = min(1.0, area / 900.0) if area <= max_good_area else max(0.3, 1.0 - (area - max_good_area) / 25000.0)
        score = 0.45 + 0.30 * size_score + 0.10 * min(1.0, extent / 0.55)
        if has_color:
            score += 0.08
        elif cname == "any":
            score -= 0.08
        if cam_name == "head" and y0 >= 385 and 195 <= x0 and x1 <= 445:
            score -= 0.35
        if (words & {"bin", "dustbin", "trash", "trashcan", "basket", "container"}) and cam_name == "head":
            if cname == "black" and (x0 <= 160 or x1 >= 480) and area >= 900:
                score += 0.25
            elif 175 <= x0 and x1 <= 465 and 140 <= y0 and y1 <= 350 and area <= 3500:
                score -= 0.28
        if "bottle" in words and cam_name == "head":
            if aspect >= 1.15:
                score += 0.08
            elif aspect < 0.85:
                score -= 0.15
        elif "bowl" in words and cam_name == "head":
            if y0 >= 175 and 0.55 <= aspect <= 1.30 and bh >= 22 and bw >= 28:
                score += 0.08
            else:
                score -= 0.18
        elif "mug" in words and cam_name == "head":
            if y0 >= 165 and 0.55 <= aspect <= 1.35 and 600 <= area <= 4200:
                score += 0.12
            elif y0 < 140 or area > 4300:
                score -= 0.22
        elif "key" in words and "keyhole" not in words and cam_name == "head":
            if 65 <= area <= 280 and 8 <= bw <= 32 and 14 <= bh <= 36 and 210 <= x0 and x1 <= 430 and 220 <= y0 and y1 <= 298:
                score += 0.36
            elif area > 350 or x0 < 200 or x1 > 440 or y0 < 210 or y1 > 300:
                score -= 0.28
        elif (words & {"keyhole", "lock", "slot"}) and cam_name == "head":
            if 1200 <= area <= 5500 and 0.45 <= aspect <= 1.25 and y0 >= 180:
                score += 0.18
            elif area < 600:
                score -= 0.20
        elif (words & {"block", "blocks", "cube", "cubes"}) and cam_name == "head":
            if 140 <= area <= 850 and 11 <= bw <= 38 and 11 <= bh <= 38 and 0.60 <= aspect <= 1.55 and y0 >= 155 and x0 >= 110 and x1 <= 530:
                score += 0.24
            elif area > 1000 or area < 110 or y0 < 145 or x0 < 100 or x1 > 540:
                score -= 0.25
        return float(np.clip(score, 0.26, 0.98))

    def _segment_points(
        self,
        rgb: np.ndarray,
        hsv: np.ndarray,
        lab: np.ndarray,
        bg: np.ndarray,
        med_lab: tuple[float, float, float],
        valid: np.ndarray,
        rmask: np.ndarray,
        points: list[tuple[float, float]],
        labels: list[int] | None,
        view: Any | None = None,
    ) -> list[Segment]:
        h, w = rgb.shape[:2]
        lbls = [1] * len(points) if labels is None else [int(v) for v in labels]
        pos_pts = [(min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1))
                   for (x, y), l in zip(points, lbls) if l == 1]
        neg_pts = [(min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1))
                   for (x, y), l in zip(points, lbls) if l == 0]
        if not pos_pts:
            return []

        x0, y0 = pos_pts[0]
        allow = ~rmask if not rmask[y0, x0] else np.ones((h, w), dtype=bool)
        base_mask = valid if valid[y0, x0] else allow
        dl = lab[:, :, 0] - bg[:, :, 0]
        med_dl = lab[:, :, 0] - med_lab[0]
        dab = np.hypot(lab[:, :, 1] - bg[:, :, 1], lab[:, :, 2] - bg[:, :, 2])
        med_dab = np.hypot(lab[:, :, 1] - med_lab[1], lab[:, :, 2] - med_lab[2])
        is_rgbd_view = view is not None and getattr(view, "table_z", None) is not None
        fg_raw = base_mask & ((dab >= 13.0) | (med_dab >= 14.0) | (dl >= 24.0) | (dl <= -32.0) | (is_rgbd_view & ((med_dl >= 20.0) | (med_dl <= -22.0))))
        fg_mask = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        fg_mask = binary_fill_holes(fg_mask) & base_mask
        if is_rgbd_view and not fg_mask[y0, x0]:
            fg_wide = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
            fg_wide = binary_fill_holes(fg_wide) & base_mask
            if fg_wide[y0, x0]:
                fg_mask = fg_mask | fg_wide
        if getattr(view, "depth", None) is None and not fg_mask[max(0, y0 - 2):min(h, y0 + 3), max(0, x0 - 2):min(w, x0 + 3)].any():
            if not is_rgbd_view:
                return []
            # Fallback for uniform fixture surfaces (e.g. wooden cabinet top or grey stove plate)
            lab_u8_fb = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            ff_fb = np.zeros((h + 2, w + 2), dtype=np.uint8)
            ff_fb[1:-1, 1:-1][~base_mask] = 1
            cv2.floodFill(lab_u8_fb, ff_fb, (x0, y0), 0, (10, 10, 10), (10, 10, 10), 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE)
            reg_fb = binary_fill_holes((ff_fb[1:-1, 1:-1] == 255)) & base_mask
            area_fb = int(np.count_nonzero(reg_fb))
            if 25 <= area_fb <= 28000:
                fg_mask = fg_mask | reg_fb
            else:
                return []
        use_mask = fg_mask
        candidates: list[Segment] = []
        has_valid_depth = False
        depth_map = getattr(view, "depth", None) if view is not None else None
        if depth_map is not None and hasattr(view, "back_project"):
            try:
                d = np.asarray(depth_map, dtype=float)
                d0 = view.depth_at((x0, y0)) if hasattr(view, "depth_at") else float(d[y0, x0])
                if d0 is not None and np.isfinite(d0) and 0.02 < d0 < 2.2:
                    has_valid_depth = True
                    ys_g, xs_g = np.mgrid[0:h, 0:w]
                    pts = view.back_project(xs_g.reshape(-1).astype(float), ys_g.reshape(-1).astype(float), np.where(np.isfinite(d), d, d0).reshape(-1)).reshape(h, w, 3)
                    p0 = pts[y0, x0]
                    in_ws = valid & (pts[:, :, 0] > 0.12) & (pts[:, :, 0] < 0.90) & (pts[:, :, 1] > -0.50) & (pts[:, :, 1] < 0.50) & (pts[:, :, 2] > -0.06) & (pts[:, :, 2] < 0.25)
                    z_table = -0.011
                    if np.count_nonzero(in_ws) >= 200:
                        hist, edges = np.histogram(pts[:, :, 2][in_ws], bins=80, range=(-0.05, 0.18))
                        z_table = float(0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]))
                    dist_3d = np.linalg.norm(pts - p0, axis=2)
                    depth_near = np.isfinite(d) & (np.abs(d - d0) <= 0.065) & (dist_3d <= 0.22) & (~rmask)
                    if p0[2] > z_table + 0.006:
                        depth_near = depth_near & (pts[:, :, 2] > z_table + 0.003)
                    use_mask = (fg_mask | (pts[:, :, 2] > z_table + 0.005)) & depth_near
                    use_mask[max(0, y0 - 2):min(h, y0 + 3), max(0, x0 - 2):min(w, x0 + 3)] = True
                    for d_tol, r_tol, sc_d in ((0.030, 0.12, 0.93), (0.050, 0.18, 0.89)):
                        d_band = np.isfinite(d) & (np.abs(d - d0) <= d_tol) & (dist_3d <= r_tol) & (~rmask)
                        if p0[2] > z_table + 0.006:
                            d_band = d_band & (pts[:, :, 2] > max(z_table + 0.004, p0[2] - 0.09))
                        d_band = cv2.morphologyEx(d_band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
                        num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(d_band.astype(np.uint8))
                        hit_lbl = int(lbl_c[y0, x0])
                        if hit_lbl > 0:
                            comp_d = lbl_c == hit_lbl
                            area_d = int(st_c[hit_lbl, cv2.CC_STAT_AREA])
                            if 18 <= area_d <= int(0.25 * h * w) and not any(comp_d[ny, nx] for nx, ny in neg_pts):
                                candidates.append(Segment(mask=comp_d, score=sc_d, area=area_d, box=_box_of(comp_d)))
            except Exception:
                pass

        for cname in ("red", "turquoise", "violet", "white", "black", "brown", "blue", "green", "yellow", "orange", "pink", "grey", "any"):
            cmask = _color_band_mask(cname, rgb, hsv, lab, bg, med_lab, use_mask)
            for comp, box, area in self._extract_components(cmask, min_area=20, max_share=0.35):
                patch = comp[max(0, y0 - 4):min(h, y0 + 5), max(0, x0 - 4):min(w, x0 + 5)]
                if not patch.any():
                    continue
                if any(comp[ny, nx] for nx, ny in neg_pts):
                    continue
                pos_hit = sum(1 for px, py in pos_pts if comp[max(0, py - 2):min(h, py + 3), max(0, px - 2):min(w, px + 3)].any())
                size_sc = min(1.0, area / 600.0)
                bx0, by0, bx1, by1 = box
                bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
                cam_n = getattr(view, "cam", "head") if view is not None else "head"
                strip_pen = 0.22 if (bw >= 65 and (bh <= 48 or (cam_n == "head" and area >= 3200) or bw >= 1.8 * bh)) else 0.0
                if is_rgbd_view and ("wrist" not in cam_n) and (bw > 115 and bh > 110):
                    strip_pen += 0.12
                sc = 0.65 + 0.18 * size_sc + 0.10 * (pos_hit / len(pos_pts)) - (0.08 if cname == "any" else 0.0) - strip_pen
                candidates.append(Segment(mask=comp, score=float(np.clip(sc, 0.30, 0.96)), area=area, box=box))
                if not is_rgbd_view and bh <= 42 and bw >= max(42, int(1.6 * bh)) and len(pos_pts) == 1:
                    strip = rgb[by0:by1 + 1, bx0:bx1 + 1].astype(float)
                    if strip.shape[1] >= 12:
                        col_diff = np.mean(np.linalg.norm(np.diff(strip, axis=1), axis=2), axis=0)
                        col_luma = np.mean(strip, axis=(0, 2))
                        rx = x0 - bx0
                        left_cut, best_l = max(0, rx - 12), -1.0
                        for d_px in range(5, min(22, rx + 1)):
                            idx = rx - d_px
                            if 0 <= idx < len(col_diff):
                                val = col_diff[idx] + max(0.0, 185.0 - col_luma[idx]) * 0.8
                                if val > best_l and (col_diff[idx] >= 32.0 or col_luma[idx] <= 175.0):
                                    best_l, left_cut = val, idx + 1
                        right_cut, best_r = min(bw - 1, rx + 12), -1.0
                        for d_px in range(5, min(22, bw - rx)):
                            idx = rx + d_px - 1
                            if 0 <= idx < len(col_diff):
                                val = col_diff[idx] + max(0.0, 185.0 - col_luma[idx]) * 0.8
                                if val > best_r and (col_diff[idx] >= 32.0 or col_luma[idx] <= 175.0):
                                    best_r, right_cut = val, idx
                        if best_l > 0 or best_r > 0:
                            if not (12 <= right_cut - left_cut + 1 <= 34):
                                left_cut, right_cut = max(0, rx - 11), min(bw - 1, rx + 11)
                            sub = np.zeros_like(comp)
                            sub[by0:by1 + 1, bx0 + left_cut:bx0 + right_cut + 1] = binary_fill_holes(comp[by0:by1 + 1, bx0 + left_cut:bx0 + right_cut + 1])
                            sub[max(0, y0 - 1):min(h, y0 + 2), max(0, x0 - 1):min(w, x0 + 2)] = True
                            sub_area = int(np.count_nonzero(sub))
                            if sub_area >= 100 and sub[y0, x0] and not any(sub[ny, nx] for nx, ny in neg_pts):
                                candidates.append(Segment(mask=sub, score=0.955, area=sub_area, box=_box_of(sub)))

        cam_n_pt = getattr(view, "cam", "head") if view is not None else "head"
        is_wrist_pt = ("wrist" in cam_n_pt) or ("hand" in cam_n_pt)
        if not has_valid_depth and is_rgbd_view:
            fg_base = base_mask & ((dab >= 12.0) | (med_dab >= 13.0) | (dl >= 22.0) | (dl <= -28.0))
            fg_base = cv2.morphologyEx(fg_base.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
            fg_obj = binary_fill_holes(cv2.morphologyEx(fg_base.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) & base_mask
            num_f, lbl_f, st_f, _ = cv2.connectedComponentsWithStats(fg_obj.astype(np.uint8))
            hit_f = int(lbl_f[y0, x0])
            if hit_f == 0 or int(st_f[hit_f, cv2.CC_STAT_AREA]) < 950:
                fg_obj9 = binary_fill_holes(cv2.morphologyEx(fg_base.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0) & base_mask
                num_9, lbl_9, st_9, _ = cv2.connectedComponentsWithStats(fg_obj9.astype(np.uint8))
                hit_9 = int(lbl_9[y0, x0])
                if hit_9 > 0 and int(st_9[hit_9, cv2.CC_STAT_AREA]) <= int(0.22 * h * w):
                    if hit_f == 0 or (int(st_9[hit_9, cv2.CC_STAT_AREA]) > 4.0 * int(st_f[hit_f, cv2.CC_STAT_AREA]) and int(st_9[hit_9, cv2.CC_STAT_AREA]) >= 8000):
                        lbl_f, hit_f = lbl_9, hit_9
            if hit_f == 0:
                patch_f = lbl_f[max(0, y0 - 2):min(h, y0 + 3), max(0, x0 - 2):min(w, x0 + 3)]
                nz_f = patch_f[patch_f > 0]
                if len(nz_f):
                    hit_f = int(nz_f[0])
            if hit_f > 0:
                comp_f = binary_fill_holes(lbl_f == hit_f) & base_mask
                bx0_f, by0_f, bx1_f, by1_f = _box_of(comp_f)
                bw_f, bh_f = bx1_f - bx0_f + 1, by1_f - by0_f + 1
                if is_wrist_pt and bw_f > 150:
                    cols_f = np.arange(bx0_f, bx1_f + 1)
                    col_h = np.array([int(np.count_nonzero(comp_f[:, c])) for c in cols_f])
                    rel_u = x0 - bx0_f
                    ref_h = max(col_h[max(0, rel_u - 5):min(bw_f, rel_u + 6)], default=1)
                    if rel_u < bw_f // 2:
                        for c_idx in range(max(rel_u + 15, 30), bw_f - 10):
                            if col_h[c_idx] <= 0.55 * ref_h:
                                comp_f = comp_f.copy()
                                comp_f[:, bx0_f + c_idx:] = False
                                break
                    else:
                        for c_idx in range(min(rel_u - 15, bw_f - 30), 10, -1):
                            if col_h[c_idx] <= 0.55 * ref_h:
                                comp_f = comp_f.copy()
                                comp_f[:, :bx0_f + c_idx + 1] = False
                                break
                elif not is_wrist_pt and bh_f > 75 and bw_f <= 95 and int(np.count_nonzero(comp_f)) > 3200:
                    rows_f = np.arange(by0_f, by1_f + 1)
                    row_xs = [np.nonzero(comp_f[r])[0] for r in rows_f]
                    row_lo = np.array([xs.min() if len(xs) else np.nan for xs in row_xs])
                    row_hi = np.array([xs.max() if len(xs) else np.nan for xs in row_xs])
                    row_mid = 0.5 * (row_lo + row_hi)
                    row_w = row_hi - row_lo + 1
                    rel_v = y0 - by0_f
                    r_band_lo = max(2, rel_v - 10)
                    r_band_hi = min(bh_f - 2, rel_v + 8)
                    loc_lo, loc_hi = float(np.nanmedian(row_lo[r_band_lo:r_band_hi])), float(np.nanmedian(row_hi[r_band_lo:r_band_hi]))
                    top_lo, top_hi = float(np.nanmedian(row_lo[4:min(22, bh_f // 2)])), float(np.nanmedian(row_hi[4:min(22, bh_f // 2)]))
                    if (top_hi - top_lo) < (loc_hi - loc_lo) and (top_lo - 6) <= x0 <= (top_hi + 6):
                        loc_lo, loc_hi = top_lo, top_hi
                    loc_w = max(20.0, loc_hi - loc_lo + 1.0)
                    bot_lo = float(np.nanmedian(row_lo[max(bh_f // 2, bh_f - 24):-3]))
                    bot_hi = float(np.nanmedian(row_hi[max(bh_f // 2, bh_f - 24):-3]))
                    bot_w = max(20.0, bot_hi - bot_lo + 1.0)
                    if bh_f >= 115 and (rel_v < 0.48 * bh_f or abs(0.5 * (loc_lo + loc_hi) - 0.5 * (bot_lo + bot_hi)) >= 12.0):
                        comp_f = comp_f.copy()
                        if rel_v < 0.48 * bh_f:
                            x_min_c, x_max_c = int(loc_lo - 5), int(loc_hi + 4)
                            comp_f[:, :max(0, x_min_c)] = False
                            comp_f[:, min(w, x_max_c + 1):] = False
                            max_r = min(bh_f, max(rel_v + 24, int(1.45 * loc_w)))
                            comp_f[by0_f + max_r:, :] = False
                            for r_i in range(max(rel_v + 5, 20), max_r):
                                xs_r = np.nonzero(comp_f[by0_f + r_i])[0]
                                if len(xs_r) < 6 or xs_r.min() > 0.5 * (loc_lo + loc_hi):
                                    comp_f[by0_f + r_i:, :] = False
                                    break
                        else:
                            x_min_c, x_max_c = int(bot_lo - 4), int(bot_hi + 5)
                            comp_f[:, :max(0, x_min_c)] = False
                            comp_f[:, min(w, x_max_c + 1):] = False
                            min_r = max(0, min(rel_v - 18, bh_f - int(1.90 * bot_w)))
                            comp_f[:by0_f + min_r, :] = False
                            for r_i in range(min(rel_v - 5, bh_f - 20), min_r - 1, -1):
                                xs_r = np.nonzero(comp_f[by0_f + r_i])[0]
                                if len(xs_r) < 6 or xs_r.max() < 0.5 * (bot_lo + bot_hi):
                                    comp_f[:by0_f + r_i + 1, :] = False
                                    break
                    elif bh_f > 95:
                        jumps = np.abs(np.diff(row_mid))
                        if rel_v < bh_f // 2:
                            for r_idx in range(max(rel_v + 8, 25), min(bh_f - 10, rel_v + 55)):
                                if jumps[r_idx] > 3.0 or row_w[r_idx] < 0.65 * row_w[rel_v]:
                                    comp_f = comp_f.copy()
                                    comp_f[by0_f + r_idx + 1:, :] = False
                                    break
                        else:
                            for r_idx in range(rel_v - 8, max(10, rel_v - 55), -1):
                                if jumps[r_idx - 1] > 3.0 or row_w[r_idx] < 0.65 * row_w[rel_v]:
                                    comp_f = comp_f.copy()
                                    comp_f[:by0_f + r_idx, :] = False
                                    break
                comp_f[y0, x0] = True
                area_f = int(np.count_nonzero(comp_f))
                bx0_c, by0_c, bx1_c, by1_c = _box_of(comp_f)
                bw_c, bh_c = bx1_c - bx0_c + 1, by1_c - by0_c + 1
                max_area_f = int(0.22 * h * w) if is_wrist_pt else min(18500, int(0.08 * h * w))
                box_ok_f = True if is_wrist_pt else (bw_c <= 170 and bh_c <= 190)
                if 35 <= area_f <= max_area_f and box_ok_f and not any(comp_f[ny, nx] for nx, ny in neg_pts):
                    size_sc_f = min(1.0, area_f / 600.0)
                    candidates.append(Segment(mask=comp_f, score=float(0.75 + 0.195 * size_sc_f), area=area_f, box=(bx0_c, by0_c, bx1_c, by1_c)))

        lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        for tol, base_sc in ((10, 0.86), (16, 0.82), (24, 0.76)):
            ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
            ff_mask[1:-1, 1:-1][~use_mask] = 1
            flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE
            cv2.floodFill(lab_u8, ff_mask, (x0, y0), 0, (tol, tol, tol), (tol, tol, tol), flags)
            region = (ff_mask[1:-1, 1:-1] == 255) & use_mask
            region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            region = binary_fill_holes(region) & use_mask
            area = int(np.count_nonzero(region))
            if area < 20 or area > int(0.30 * h * w):
                continue
            if any(region[ny, nx] for nx, ny in neg_pts):
                continue
            box_ff = _box_of(region)
            bw_ff, bh_ff = box_ff[2] - box_ff[0] + 1, box_ff[3] - box_ff[1] + 1
            if not has_valid_depth and is_rgbd_view:
                if not is_wrist_pt and (area > 18500 or bw_ff > 170 or bh_ff > 190):
                    continue
                sc_ff = base_sc * (0.55 + 0.45 * min(1.0, area / 500.0))
            else:
                sc_ff = base_sc
            candidates.append(Segment(mask=region, score=float(sc_ff), area=area, box=box_ff))

        return self._dedup(candidates)

    def _segment_box(
        self,
        rgb: np.ndarray,
        lab: np.ndarray,
        bg: np.ndarray,
        allow: np.ndarray,
        box: tuple[float, float, float, float],
    ) -> list[Segment]:
        h, w = rgb.shape[:2]
        bx0, by0, bx1, by1 = (int(round(v)) for v in box)
        x0, x1 = max(0, min(bx0, bx1)), min(w - 1, max(bx0, bx1))
        y0, y1 = max(0, min(by0, by1)), min(h - 1, max(by0, by1))
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return []
        in_box = np.zeros((h, w), dtype=bool)
        in_box[y0:y1 + 1, x0:x1 + 1] = True
        in_box &= allow
        de = np.linalg.norm(lab - bg, axis=2)
        sub_de = de[y0:y1 + 1, x0:x1 + 1]
        thresh = max(12.0, float(np.percentile(sub_de, 45)))
        fg = (de >= thresh) & in_box
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
        fg = binary_fill_holes(fg) & in_box
        comps = self._extract_components(fg, min_area=15, max_share=0.5)
        if not comps:
            area = int(np.count_nonzero(in_box))
            return [Segment(mask=in_box, score=0.55, area=area, box=_box_of(in_box))] if area >= 15 else []
        comps.sort(key=lambda item: item[2], reverse=True)
        return [Segment(mask=c, score=0.85, area=a, box=b) for c, b, a in comps[:4]]

    @staticmethod
    def _dedup(segments: list[Segment], iou_thresh: float = 0.80, contain_thresh: float = 0.88) -> list[Segment]:
        kept: list[Segment] = []
        for seg in sorted(segments, key=lambda s: (-s.score, -s.area)):
            skip = False
            for k in kept:
                inter = int(np.count_nonzero(seg.mask & k.mask))
                if inter == 0:
                    continue
                union = int(np.count_nonzero(seg.mask | k.mask))
                if inter / max(1, union) > iou_thresh:
                    skip = True
                    break
                if max(seg.area, k.area) <= 4500 and inter / max(1, min(seg.area, k.area)) > contain_thresh:
                    skip = True
                    break
            if not skip:
                kept.append(seg)
        return kept

    def segment(
        self,
        image: np.ndarray,
        *,
        text: str | None = None,
        points: list[tuple[float, float]] | None = None,
        labels: list[int] | None = None,
        box: tuple[float, float, float, float] | None = None,
        threshold: float = 0.25,
        min_score: float | None = None,
        mask_threshold: float = 0.0,
        max_masks: int = 8,
        view: Any | None = None,
        **kwargs: Any,
    ) -> list[Segment]:
        if text is None and "query" in kwargs:
            text = kwargs.pop("query")
        if min_score is not None:
            threshold = float(min_score)
        rgb = np.asarray(image, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB uint8 image, got {rgb.shape}")
        h, w = rgb.shape[:2]
        valid, rmask = _workspace_mask((h, w), view)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        bg, med_lab = _background_lab(lab, valid)
        cam_name = getattr(view, "cam", "head") if view is not None else "head"
        is_wrist = ("wrist" in cam_name) or ("hand" in cam_name)

        if points is not None:
            if is_wrist and points:
                px0, py0 = points[0]
                if px0 <= 38 or px0 >= w - 39 or py0 <= 12 or py0 >= h - 13:
                    return []
            out = self._segment_points(rgb, hsv, lab, bg, med_lab, valid, rmask, points, labels, view=view)
            if is_wrist:
                out = [seg for seg in out if not ((seg.box[0] <= 4 or seg.box[2] >= w - 5) and (seg.box[2] - seg.box[0] + 1) <= 150)]
            return out[:max_masks]

        if box is not None:
            out = self._segment_box(rgb, lab, bg, ~rmask, box)
            return out[:max_masks]

        colors, words = _parse_query(text)
        if (words & {"keyhole", "slot"}) and not colors:
            gray = rgb.astype(np.float32).mean(axis=2)
            dl = lab[:, :, 0] - bg[:, :, 0]
            dark = (gray < 65.0) & (dl <= -70.0) & valid
            num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8))
            kh_segs: list[Segment] = []
            for idx_cc in range(1, num_cc):
                area_cc = int(stats_cc[idx_cc, cv2.CC_STAT_AREA])
                x0_cc, y0_cc, bw_cc, bh_cc = (int(stats_cc[idx_cc, k]) for k in range(4))
                comp_cc = labels_cc == idx_cc
                if float(gray[comp_cc].min()) > 25.0:
                    continue
                if cam_name == "head":
                    if not (15 <= area_cc <= 180 and 175 <= x0_cc <= 465 and 180 <= y0_cc <= 345 and bw_cc <= 36 and bh_cc <= 36):
                        continue
                    ring = (cv2.dilate(comp_cc.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0) & (~comp_cc)
                    ring_l = float(np.median(lab[:, :, 0][ring])) if np.any(ring) else 0.0
                    if ring_l < 75.0:
                        continue
                    mask_out = (cv2.dilate(comp_cc.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) if area_cc < 45 else comp_cc
                    out_area = int(np.count_nonzero(mask_out))
                    kh_segs.append(Segment(mask=mask_out, score=0.97, area=out_area, box=_box_of(mask_out)))
                else:
                    if not (100 <= area_cc <= 950 and 45 <= x0_cc and x0_cc + bw_cc <= w - 45 and 45 <= y0_cc and y0_cc + bh_cc <= h - 45 and bw_cc <= 90 and bh_cc <= 90):
                        continue
                    ring = (cv2.dilate(comp_cc.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (~comp_cc)
                    ring_l = float(np.median(lab[:, :, 0][ring])) if np.any(ring) else 0.0
                    if ring_l < 75.0:
                        continue
                    kh_segs.append(Segment(mask=comp_cc, score=0.97, area=area_cc, box=_box_of(comp_cc)))
            if kh_segs:
                return kh_segs[:max_masks]

        if words & {"floor", "table", "tabletop", "surface", "counter"}:
            dab = np.hypot(lab[:, :, 1] - bg[:, :, 1], lab[:, :, 2] - bg[:, :, 2])
            dl = lab[:, :, 0] - bg[:, :, 0]
            fg = ((dab > 14.0) | (dl > 28.0) | (dl < -36.0)) & valid
            bare = valid & (~fg)
            area = int(np.count_nonzero(bare))
            if area >= 60:
                return [Segment(mask=bare, score=0.95, area=area, box=_box_of(bare))]
            return []

        candidates: list[Segment] = []
        target_colors = colors if colors else [
            "red", "turquoise", "violet", "white", "black", "brown",
            "blue", "green", "yellow", "orange", "pink", "grey", "any"
        ]
        depth_map = getattr(view, "depth", None) if view is not None else None
        pts_3d = None
        z_table = -0.011
        if depth_map is not None and hasattr(view, "back_project"):
            try:
                d = np.asarray(depth_map, dtype=float)
                if np.any(np.isfinite(d) & (d > 0.02)):
                    ys_g, xs_g = np.mgrid[0:h, 0:w]
                    pts_3d = view.back_project(xs_g.reshape(-1).astype(float), ys_g.reshape(-1).astype(float), np.where(np.isfinite(d), d, 1.0).reshape(-1)).reshape(h, w, 3)
                    in_ws = valid & (pts_3d[:, :, 0] > 0.12) & (pts_3d[:, :, 0] < 0.90) & (pts_3d[:, :, 1] > -0.50) & (pts_3d[:, :, 1] < 0.50) & (pts_3d[:, :, 2] > -0.06) & (pts_3d[:, :, 2] < 0.25)
                    if np.count_nonzero(in_ws) >= 200:
                        hist, edges = np.histogram(pts_3d[:, :, 2][in_ws], bins=80, range=(-0.05, 0.18))
                        z_table = float(0.5 * (edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]))
            except Exception:
                pts_3d = None

        color_valid = valid
        if pts_3d is not None and not (words & {"stove", "burner", "region", "mat", "coaster", "plate"}):
            color_valid = valid & (pts_3d[:, :, 2] > z_table + 0.004)

        def _adj_3d(comp_mask: np.ndarray, base_score: float) -> float:
            if pts_3d is None:
                return base_score
            c_pts = pts_3d[comp_mask]
            if len(c_pts) < 15:
                return base_score
            top_h = float(np.percentile(c_pts[:, 2], 97) - z_table)
            q95 = np.percentile(c_pts[:, :2], 95, axis=0)
            q05 = np.percentile(c_pts[:, :2], 5, axis=0)
            spans = np.sort(q95 - q05)
            min_xy, max_xy = float(spans[0]), float(spans[1])
            sc_out = base_score
            if words & {"bowl", "ramekin"}:
                sc_out += 0.15 if (0.055 <= max_xy <= 0.19 and 0.026 <= top_h <= 0.11) else -0.24
            elif words & {"plate", "coaster"}:
                sc_out += 0.15 if (0.095 <= max_xy <= 0.26 and 0.004 <= top_h <= 0.026 and min_xy / max(max_xy, 1e-4) >= 0.65) else -0.24
            elif words & {"mug", "cup", "can", "ketchup", "milk", "soup", "salad"}:
                sc_out += 0.15 if (0.035 <= max_xy <= 0.15 and 0.048 <= top_h <= 0.18) else -0.22
            elif words & {"bottle", "wine"}:
                sc_out += 0.18 if (0.030 <= max_xy <= 0.19 and top_h >= 0.09) else -0.28
            elif words & {"stove", "burner"}:
                sc_out += 0.16 if (0.15 <= max_xy <= 0.36 and 0.015 <= top_h <= 0.065) else -0.24
            elif words & {"cheese", "butter", "pudding", "chocolate", "box"}:
                sc_out += 0.16 if (0.030 <= max_xy <= 0.088 and min_xy <= 0.062 and 0.008 <= top_h <= 0.040) else -0.24
            elif words & {"drawer", "cabinet", "rack", "microwave", "basket"}:
                sc_out += 0.16 if (max_xy >= 0.13 and top_h >= 0.08) else -0.22
            return float(np.clip(sc_out, 0.20, 0.97))

        for cname in target_colors:
            cmask = _color_band_mask(cname, rgb, hsv, lab, bg, med_lab, color_valid)
            for comp, cbox, area in self._extract_components(cmask, min_area=45, max_share=0.35):
                if is_wrist:
                    bx0, by0, bx1, by1 = cbox
                    if (bx0 <= 4 or bx1 >= w - 5) and (bx1 - bx0 + 1) <= 150:
                        continue
                sc = self._score_candidate(comp, cbox, area, words, cam_name, bool(colors), cname)
                sc = _adj_3d(comp, sc)
                candidates.append(Segment(mask=comp, score=sc, area=area, box=cbox))

        if pts_3d is not None:
            for z_off in (0.006, 0.015):
                elev = valid & (pts_3d[:, :, 2] > z_table + z_off) & (pts_3d[:, :, 2] < z_table + 0.42)
                for comp, cbox, area in self._extract_components(elev, min_area=55, max_share=0.35):
                    if is_wrist:
                        bx0, by0, bx1, by1 = cbox
                        if (bx0 <= 4 or bx1 >= w - 5) and (bx1 - bx0 + 1) <= 150:
                            continue
                    sc = 0.74 + 0.10 * min(1.0, area / 1200.0)
                    if colors:
                        best_c = max(float(np.mean(_color_band_mask(cn, rgb, hsv, lab, bg, med_lab, comp))) for cn in colors)
                        if best_c >= 0.25:
                            sc += 0.16 * min(1.0, best_c / 0.5)
                        else:
                            sc -= 0.25
                    sc = _adj_3d(comp, sc)
                    candidates.append(Segment(mask=comp, score=sc, area=area, box=cbox))

        deduped = [s for s in self._dedup(candidates) if s.score >= threshold]
        return deduped[:max_masks]



class LocalRGBSegmenter(LocalGeometricSegmenter):
    """Pure-RGB 2D local geometric instance segmenter (never reads or uses depth arrays)."""

    def segment(self, image: np.ndarray, *, view=None, text=None, points=None, labels=None,
                box=None, min_score: float = 0.0, max_masks: int = 8) -> list[Segment]:
        if view is not None and getattr(view, "depth", None) is not None:
            # Wrap view so depth is strictly invisible in the pure-RGB pipeline
            class _RGBOnlyViewProxy:
                def __init__(self, v):
                    self._v = v
                    self.depth = None
                def __getattr__(self, name):
                    return getattr(self._v, name)
            view = _RGBOnlyViewProxy(view)
        return super().segment(
            image, view=view, text=text, points=points, labels=labels,
            box=box, min_score=min_score, max_masks=max_masks,
        )
