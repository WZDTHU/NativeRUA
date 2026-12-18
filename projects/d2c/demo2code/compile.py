"""Compile public visual/state anchors and demonstrated poses into clean SDK stages.

Generated actor code uses only public RoboCasa SDK calls (`robot.goto`, `arc`,
`push_arc`, `gripper`, `drive`, `home`, `wait`, `measure`, `to_world`, `state`,
`look`, `task`). Offline trajectory scaffolding (`demo_start`, `demo_anchor`,
custom offline helper defs) is resolved at compile time and never emitted into
supervised model targets.
"""
import ast
import math


def simplify(poses, position_tolerance=.008, angle_tolerance=4.):
    """SE(3) interpolation bound; caller must keep gripper boundaries separate."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
    if len(poses) < 3:
        return list(range(len(poses)))
    data = np.asarray(poses, float)
    if data.shape[1] != 7 or not np.isfinite(data).all():
        raise ValueError('Expected finite [time,x,y,z,pitch,yaw,roll]')
    if not (np.diff(data[:, 0]) > 0).all():
        raise ValueError('Times must increase')
    rotations = Rotation.from_euler('ZYX', data[:, [5, 4, 6]], degrees=True)
    keep = {0, len(data) - 1}

    def visit(a, b):
        if b <= a + 1:
            return
        t = (data[a + 1:b, 0] - data[a, 0]) / (data[b, 0] - data[a, 0])
        xyz = data[a, 1:4] + t[:, None] * (data[b, 1:4] - data[a, 1:4])
        pos = np.linalg.norm(data[a + 1:b, 1:4] - xyz, axis=1) / position_tolerance
        rot = Slerp([0, 1], rotations[[a, b]])(t)
        angle = (rot.inv() * rotations[a + 1:b]).magnitude() * 180 / math.pi / angle_tolerance
        error = np.maximum(pos, angle)
        k = int(np.argmax(error))
        if error[k] > 1:
            pivot = a + 1 + k
            keep.add(pivot)
            visit(a, pivot)
            visit(pivot, b)

    visit(0, len(data) - 1)
    return sorted(keep)


def fit_hinge_arc(poses, *, holding=True, min_angle_deg=18.0, max_radial_error=0.022,
                  max_axial_drift=0.036):
    """Detect whether a 3-D pose trace follows a hinged circular arc about x, y or z."""
    import numpy as np
    if not holding or len(poses) < 8:
        return None
    data = np.asarray(poses, float)
    pts = data[:, 1:4]
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    if chord < 0.08:
        return None
    candidates = (('z', 0, 1, 2), ('y', 2, 0, 1), ('x', 1, 2, 0))
    best = None
    for axis_name, iu, iv, ia in candidates:
        axial_span = float(np.ptp(pts[:, ia]))
        if axial_span > max_axial_drift:
            continue
        u, v = pts[:, iu], pts[:, iv]
        a_mat = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
        b_vec = u * u + v * v
        sol, _, rank, _ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
        if rank < 3:
            continue
        cu, cv, c0 = float(sol[0]), float(sol[1]), float(sol[2])
        r_sq = c0 + cu * cu + cv * cv
        if r_sq <= 0:
            continue
        radius = math.sqrt(r_sq)
        if not 0.09 <= radius <= 0.90:
            continue
        radii = np.hypot(u - cu, v - cv)
        max_rad_err = float(np.max(np.abs(radii - radius)))
        if max_rad_err > max_radial_error:
            continue
        line_dir = pts[-1] - pts[0]
        line_norm = np.linalg.norm(line_dir)
        if line_norm < 1e-6:
            continue
        sagitta = float(np.max(np.linalg.norm(np.cross(pts - pts[0], line_dir / line_norm), axis=1)))
        if sagitta < max(0.028, 1.8 * max_rad_err):
            continue
        thetas = np.unwrap(np.arctan2(v - cv, u - cu))
        steps_deg = np.degrees(np.diff(thetas))
        total_deg = float(np.degrees(thetas[-1] - thetas[0]))
        if not min_angle_deg <= abs(total_deg) <= 175.0:
            continue
        sign = 1.0 if total_deg > 0 else -1.0
        backward = float(np.sum(np.maximum(0.0, -sign * steps_deg)))
        if backward > 0.18 * abs(total_deg):
            continue
        if holding and abs(total_deg) >= 35.0 and radius >= 0.18:
            adj_deg = sign * min(175.0, abs(total_deg) * 1.08)
        else:
            adj_deg = total_deg
        center = [0.0, 0.0, 0.0]
        center[iu], center[iv], center[ia] = cu, cv, float(np.mean(pts[:, ia]))
        score = max_rad_err + 0.5 * axial_span
        if best is None or score < best[0]:
            best = (score, {
                'primitive': 'arc' if holding else 'push_arc',
                'center': tuple(round(c, 3) for c in center),
                'angle': round(adj_deg, 1),
                'axis': axis_name,
                'radius': round(radius, 3),
                'radial_error_m': round(max_rad_err, 4),
                'axial_drift_m': round(axial_span, 4),
            })
    return best[1] if best is not None else None


def _is_zero_literal(expr):
    if expr is None:
        return True
    text = str(expr).strip()
    if not text:
        return True
    try:
        val = ast.literal_eval(text)
    except Exception:
        return False
    return isinstance(val, (list, tuple)) and len(val) == 3 and all(float(v) == 0.0 for v in val)


def _format_offset_point(var_name, offset):
    dx, dy, dz = (round(float(v), 3) for v in offset)
    return (f"(round({var_name}[0] + {dx!r}, 3), "
            f"round({var_name}[1] + {dy!r}, 3), "
            f"round({var_name}[2] + {dz!r}, 3))")


QUEUE_HELPER_LINES = [
    "import math as _m",
    "pending_ops = []",
    "_rim_off = None",
    "_rim_ang = None",
    "_last_grasp = None",
    "_slip_retried = False",
    "_homed_at_end = False",
    "",
    "def advance_queue():",
    "    global _rim_off, _rim_ang, _last_grasp, _slip_retried",
    "    s0 = robot.state()",
    "    while pending_ops:",
    "        op = pending_ops[0]",
    "        kind = op[0]",
    "        try:",
    "            if kind == 'goto':",
    "                _, pt, ang, spd, c_role, retries = op",
    "                use_pt, use_ang, use_spd = pt, ang, spd",
    "                if _rim_off is not None and getattr(s0, 'holding', False):",
    "                    dz_rim = 0.028 if (len(pending_ops) > 1 and pending_ops[1][0] == 'goto') else 0.0",
    "                    use_pt = (round(pt[0] + _rim_off[0], 3), round(pt[1] + _rim_off[1], 3), round(pt[2] + dz_rim, 3))",
    "                    if _rim_ang is not None:",
    "                        use_ang = _rim_ang",
    "                    if use_spd is None:",
    "                        use_spd = 0.11",
    "                if use_spd is not None:",
    "                    res = robot.goto(use_pt, pitch=use_ang[0], yaw=use_ang[1], roll=use_ang[2], speed=use_spd)",
    "                else:",
    "                    res = robot.goto(use_pt, pitch=use_ang[0], yaw=use_ang[1], roll=use_ang[2])",
    "                print('MOVE', res)",
    "            elif kind == 'gripper':",
    "                _, opening = op",
    "                if opening == 'open':",
    "                    _rim_off = None",
    "                    _rim_ang = None",
    "                    _last_grasp = None",
    "                res = robot.gripper(opening)",
    "                print('GRIP', res)",
    "            elif kind == 'grasp_verified':",
    "                _, gpt, gang, gmode, use_rim, gret = op",
    "                res = robot.gripper(gmode)",
    "                print('GRIP', res)",
    "            elif kind == 'rim_pick_try':",
    "                _, gpt, gang, gmode = op",
    "                bx, by = s0.base if s0.base is not None else (0.0, 0.0)",
    "                hdg = float(getattr(s0, 'heading', 0.0) or 0.0)",
    "                rel_d = ((_m.degrees(_m.atan2(gpt[1] - by, gpt[0] - bx)) - hdg + 180.0) % 360.0) - 180.0",
    "                if abs(rel_d) > 48.0:",
    "                    pr, yr = _m.radians(gang[0]), _m.radians(gang[1])",
    "                    lx, ly = -_m.sin(yr), _m.cos(yr)",
    "                    npt = (round(gpt[0] + 0.014 * lx, 3), round(gpt[1] + 0.014 * ly, 3), max(0.055, round(gpt[2] - 0.010, 3)))",
    "                    pending_ops[0:1] = [('goto', npt, gang, 0.08, 1, 0), ('gripper', 'close')]",
    "                    continue",
    "                rp_pitch = max(32.0, min(58.0, round(float(gang[0]), 1)))",
    "                res = robot.rim_pick(gpt, pitch=rp_pitch, inset=0.012, under=0.015, lift=0.06)",
    "                print('RIM_PICK', res)",
    "            elif kind == 'drive_rel':",
    "                dxy, dyaw = op[1], op[2]",
    "                tb = (round(s0.base[0] + dxy[0], 4), round(s0.base[1] + dxy[1], 4))",
    "                th = round(s0.heading + dyaw, 2)",
    "                res = robot.drive(to=tb, heading=th)",
    "                print('DRIVE', res)",
    "            elif kind == 'drive_abs':",
    "                tb, th = op[1], op[2]",
    "                res = robot.drive(to=tb, heading=th)",
    "                print('DRIVE', res)",
    "            elif kind == 'arc':",
    "                _, center, angle, axis, spd, fb_wps = op",
    "                if spd is not None:",
    "                    res = robot.arc(center, angle, axis=axis, speed=spd)",
    "                else:",
    "                    res = robot.arc(center, angle, axis=axis)",
    "                print('ARC', res)",
    "            elif kind == 'push_arc':",
    "                _, center, angle, axis, press, tilt = op",
    "                res = robot.push_arc(center, angle, axis=axis, press=press, tilt=tilt)",
    "                print('PUSH_ARC', res)",
    "            elif kind == 'home':",
    "                res = robot.home()",
    "                print('HOME', res)",
    "            elif kind == 'wait':",
    "                _, n_steps = op",
    "                res = robot.wait(n_steps)",
    "                print('WAIT', res)",
    "        except Exception as exc:",
    "            if type(exc).__name__ == 'EpisodeOver':",
    "                raise",
    "            msg = str(exc)",
    "            print('OBSERVATION_REQUIRED', msg)",
    "            if 'slipped out' in msg and _last_grasp is not None and not _slip_retried:",
    "                gpt, gang, gmode, use_rim = _last_grasp",
    "                at_now = getattr(robot.state(), 'at', gpt) or gpt",
    "                h_slip = ((at_now[0] - gpt[0]) ** 2 + (at_now[1] - gpt[1]) ** 2) ** 0.5",
    "                if (at_now[2] - gpt[2]) >= 0.022 and h_slip <= 0.075:",
    "                    _slip_retried = True",
    "                    dpt = (gpt[0], gpt[1], max(0.055, round(gpt[2] - 0.011, 3)))",
    "                    pending_ops[0:1] = [",
    "                        ('gripper', 'open'),",
    "                        ('goto', (gpt[0], gpt[1], round(gpt[2] + 0.030, 3)), gang, None, 0, 0),",
    "                        ('goto', dpt, gang, 0.08, 1, 0),",
    "                        ('grasp_verified', dpt, gang, 'close', use_rim, 1),",
    "                        op,",
    "                    ]",
    "                    robot.look(['right', 'wrist'])",
    "                    return False",
    "            if kind == 'arc' and op[5]:",
    "                pending_ops[0:1] = list(op[5])",
    "            elif kind == 'rim_pick_try':",
    "                _, gpt, gang, gmode = op",
    "                dpt = (gpt[0], gpt[1], max(0.055, round(gpt[2] - 0.010, 3)))",
    "                pending_ops[0:1] = [",
    "                    ('gripper', 'open'),",
    "                    ('goto', dpt, gang, 0.08, 1, 0),",
    "                    ('gripper', 'close'),",
    "                ]",
    "            elif kind in ('drive_rel', 'drive_abs') and (op[3] if len(op) > 3 else 0) < 2:",
    "                d_ret = op[3] if len(op) > 3 else 0",
    "                pending_ops[0] = (kind, op[1], op[2], d_ret + 1)",
    "            elif kind == 'goto' and retries < 2 and 'slipped out' not in msg:",
    "                _, pt, ang, spd, c_role, retries = op",
    "                bx, by = s0.base if s0.base is not None else (0.0, 0.0)",
    "                dx, dy, dz = pt[0] - bx, pt[1] - by, pt[2] - 1.02",
    "                dist = (dx * dx + dy * dy + dz * dz) ** 0.5",
    "                h_d = (dx * dx + dy * dy) ** 0.5",
    "                if ('from home' in msg or 'home()' in msg or 'almost straight' in msg) and retries == 0:",
    "                    pending_ops[0] = ('goto', pt, ang, spd, c_role, retries + 1)",
    "                    pending_ops.insert(0, ('home',))",
    "                elif ('with the base where it is' in msg or 'step closer' in msg or 'cannot reach' in msg) and retries == 0 and h_d > 0.25:",
    "                    step_b = (round(bx + 0.14 * dx / h_d, 4), round(by + 0.14 * dy / h_d, 4))",
    "                    cur_h = round(float(getattr(s0, 'heading', 0.0) or 0.0), 2)",
    "                    pending_ops[0] = ('goto', pt, ang, spd, c_role, 1)",
    "                    pending_ops.insert(0, ('drive_abs', step_b, cur_h, 2))",
    "                elif dist > 0.05:",
    "                    pull = 0.030 * (retries + 1)",
    "                    scale = max(0.2, (dist - pull) / dist)",
    "                    npt = (round(bx + dx * scale, 3), round(by + dy * scale, 3), round(1.02 + dz * scale, 3))",
    "                    pending_ops[0] = ('goto', npt, ang, spd, c_role, retries + 1)",
    "                else:",
    "                    pending_ops.pop(0)",
    "            else:",
    "                pending_ops.pop(0)",
    "            robot.look(['right', 'wrist'])",
    "            return False",
    "        pending_ops.pop(0)",
    "        s1 = robot.state()",
    "        obs_req = getattr(res, 'observation_required', None)",
    "        if obs_req is None:",
    "            obs_req = bool(getattr(res, 'notes', ()))",
    "        failed = (getattr(res, 'ok', True) is False) or bool(getattr(res, 'blocked', False))",
    "        if kind in ('drive_rel', 'drive_abs'):",
    "            failed = failed or (getattr(res, 'reached', True) is False)",
    "        if kind == 'drive_abs' and failed:",
    "            d_ret = op[3] if len(op) > 3 else 0",
    "            err_m_d = float(getattr(res, 'err_mm', 0.0) or 0.0)",
    "            err_a_d = float(getattr(res, 'err_deg', 0.0) or 0.0)",
    "            if d_ret < 2 and (err_m_d > 35.0 or err_a_d > 5.0):",
    "                tb, th = op[1], op[2]",
    "                cur_b = s1.base if s1.base is not None else (0.0, 0.0)",
    "                cur_h = float(getattr(s1, 'heading', th) or th)",
    "                if d_ret == 0:",
    "                    hr = _m.radians(cur_h)",
    "                    back_b = (round(cur_b[0] - 0.15 * _m.cos(hr), 4), round(cur_b[1] - 0.15 * _m.sin(hr), 4))",
    "                    pending_ops[0:0] = [('drive_abs', back_b, th, 2), ('drive_abs', tb, th, 1)]",
    "                else:",
    "                    pending_ops.insert(0, ('drive_abs', tb, th, 2))",
    "        slipped = bool(getattr(s0, 'holding', False)) and (",
    "            not getattr(s1, 'holding', False)",
    "            or abs(getattr(s1, 'width_m', 0.0) - getattr(s0, 'width_m', 0.0)) >= 0.003",
    "        )",
    "        if kind == 'rim_pick_try':",
    "            _, gpt, gang, gmode = op",
    "            if getattr(res, 'holding', False) and getattr(s1, 'holding', False):",
    "                p_pinch = getattr(res, 'pinch', gpt) or gpt",
    "                _rim_off = (round(p_pinch[0] - gpt[0], 3), round(p_pinch[1] - gpt[1], 3), 0.0)",
    "                _rim_ang = getattr(res, 'angles', None)",
    "                _last_grasp = (p_pinch, _rim_ang or gang, 'close', False)",
    "                _slip_retried = False",
    "            else:",
    "                dpt = (gpt[0], gpt[1], max(0.055, round(gpt[2] - 0.010, 3)))",
    "                pending_ops[0:0] = [",
    "                    ('gripper', 'open'),",
    "                    ('goto', dpt, gang, 0.08, 1, 0),",
    "                    ('gripper', 'close'),",
    "                ]",
    "                print('OBSERVATION_REQUIRED', res, s1)",
    "                robot.look(['right', 'wrist'])",
    "                return False",
    "        elif kind == 'grasp_verified':",
    "            _, gpt, gang, gmode, use_rim, gret = op",
    "            if getattr(res, 'holding', False) and getattr(s1, 'holding', False):",
    "                _last_grasp = (gpt, gang, gmode, use_rim)",
    "                if gret == 0:",
    "                    _slip_retried = False",
    "            elif gret < 2:",
    "                pr, yr = _m.radians(gang[0]), _m.radians(gang[1])",
    "                tx, ty, tz = _m.cos(pr) * _m.cos(yr), _m.cos(pr) * _m.sin(yr), -_m.sin(pr)",
    "                lx, ly = -_m.sin(yr), _m.cos(yr)",
    "                bx, by = s1.base if s1.base is not None else (0.0, 0.0)",
    "                hdg = float(getattr(s1, 'heading', 0.0) or 0.0)",
    "                rel_d = ((_m.degrees(_m.atan2(gpt[1] - by, gpt[0] - bx)) - hdg + 180.0) % 360.0) - 180.0",
    "                if gret == 0:",
    "                    npt = (round(gpt[0] + 0.012 * tx, 3), round(gpt[1] + 0.012 * ty, 3), max(0.055, round(gpt[2] + 0.012 * tz - 0.008, 3)))",
    "                    rec = [('gripper', 'open'), ('goto', npt, gang, 0.08, 1, 0), ('grasp_verified', gpt, gang, 'close', use_rim, 1)]",
    "                elif use_rim and abs(rel_d) <= 48.0:",
    "                    rec = [('gripper', 'open'), ('goto', (gpt[0], gpt[1], round(gpt[2] + 0.055, 3)), gang, None, 0, 0), ('rim_pick_try', gpt, gang, 'close')]",
    "                else:",
    "                    npt = (round(gpt[0] + 0.014 * lx + 0.008 * tx, 3), round(gpt[1] + 0.014 * ly + 0.008 * ty, 3), max(0.055, round(gpt[2] - 0.011, 3)))",
    "                    rec = [('gripper', 'open'), ('goto', (gpt[0], gpt[1], round(gpt[2] + 0.025, 3)), gang, None, 0, 0), ('goto', npt, gang, 0.08, 1, 0), ('gripper', 'close')]",
    "                pending_ops[0:0] = rec",
    "                print('OBSERVATION_REQUIRED', res, s1)",
    "                robot.look(['right', 'wrist'])",
    "                return False",
    "        if slipped and not getattr(s1, 'holding', False) and _last_grasp is not None and not _slip_retried:",
    "            gpt, gang, gmode, use_rim = _last_grasp",
    "            at_now = getattr(s1, 'at', gpt) or gpt",
    "            h_slip = ((at_now[0] - gpt[0]) ** 2 + (at_now[1] - gpt[1]) ** 2) ** 0.5",
    "            if (at_now[2] - gpt[2]) >= 0.022 and h_slip <= 0.075:",
    "                _slip_retried = True",
    "                dpt = (gpt[0], gpt[1], max(0.055, round(gpt[2] - 0.011, 3)))",
    "                pending_ops[0:0] = [",
    "                    ('gripper', 'open'),",
    "                    ('goto', (gpt[0], gpt[1], round(gpt[2] + 0.030, 3)), gang, None, 0, 0),",
    "                    ('goto', dpt, gang, 0.08, 1, 0),",
    "                    ('grasp_verified', dpt, gang, 'close', use_rim, 1),",
    "                    op,",
    "                ]",
    "                print('OBSERVATION_REQUIRED', res, s1)",
    "                robot.look(['right', 'wrist'])",
    "                return False",
    "        if kind == 'goto' and failed and retries == 0 and c_role == 0 and pt[2] >= 1.10 and not getattr(s0, 'holding', False):",
    "            rtxt = str(res)",
    "            if 'roll 180' in rtxt:",
    "                f_roll = round(((ang[2] + 360.0) % 360.0) - 180.0, 1)",
    "                pending_ops.insert(0, ('goto', pt, (ang[0], ang[1], f_roll), spd, c_role, 1))",
    "        if obs_req or failed or slipped:",
    "            print('OBSERVATION_REQUIRED', res, s1)",
    "            robot.look(['right', 'wrist'])",
    "            return False",
    "        s0 = s1",
    "    return True",
]


def _emit_queued_grasp_block(stage):
    """Emit anchor-relative closed-loop `grasp_verified` or `rim_pick_try` stage."""
    g = stage['grasp_op']
    anchor_expr = g.get('anchor_expression') or 'initial_at'
    demo_anchor = g.get('demo_anchor', [0.0, 0.0, 0.0])
    pose = g['pose']
    offset = tuple(round(v - ref, 3) for v, ref in zip(pose[:3], demo_anchor))
    gang = tuple(round(float(v), 1) for v in pose[3:6])
    gmode = g.get('grip_mode', 'close')
    use_rim = bool(g.get('use_rim', False))
    lines = []
    if anchor_expr and not _is_zero_literal(anchor_expr):
        lines.append(f"anchor = {anchor_expr}")
        gpt_code = _format_offset_point('anchor', offset)
    else:
        gpt_code = repr(tuple(round(float(v), 3) for v in pose[:3]))
    lines.append(f"gpt = {gpt_code}")
    if g.get('kind') == 'rim_pick_try':
        lines.append(f"pending_ops.append(('rim_pick_try', gpt, {gang!r}, {gmode!r}))")
        prim = 'rim_pick'
    else:
        lines.append(f"pending_ops.append(('grasp_verified', gpt, {gang!r}, {gmode!r}, {use_rim!r}, 0))")
        prim = 'grasp_verified'
    lines.append("if advance_queue():")
    lines.append("    print('STATE', robot.state())")
    lines.append("    robot.look(['right', 'wrist'])")
    return lines, {'stage': stage['name'], 'primitive': prim, 'input_poses': 1, 'output_poses': 1}


def _emit_queued_motion_block(stage):
    """Emit queue-based motion stage so alert boundaries yield cleanly without losing subsequent ops."""
    lines = []
    anchor_expr = stage.get('anchor_expression')
    contact_press = bool(stage.get('contact_press', False))
    overdrive_times = set(stage.get('overdrive_times', []))
    speed = stage.get('speed')
    spd_repr = repr(round(float(speed), 3)) if speed is not None else "None"

    arc = stage.get('arc')
    if arc is None and stage.get('allow_arc') and stage.get('poses'):
        arc = fit_hinge_arc(
            stage['poses'],
            holding=bool(stage.get('holding', True)),
            min_angle_deg=float(stage.get('min_arc_angle_deg', 15.0)),
            max_radial_error=float(stage.get('max_arc_radial_error', 0.014)),
        )

    if arc is not None:
        demo_ref = stage.get('demo_anchor') or stage.get('demo_start') or (0.0, 0.0, 0.0)
        center = arc['center']
        if anchor_expr and not _is_zero_literal(anchor_expr) and anchor_expr != 'robot.state().at':
            lines.append(f"anchor = {anchor_expr}")
            offset = tuple(round(c - r, 3) for c, r in zip(center, demo_ref))
            center_code = _format_offset_point('anchor', offset)
        elif anchor_expr == 'robot.state().at' and stage.get('demo_start') is not None:
            lines.append("origin_at = robot.state().at")
            offset = tuple(round(c - r, 3) for c, r in zip(center, stage['demo_start']))
            center_code = _format_offset_point('origin_at', offset)
        else:
            center_code = repr(tuple(round(float(c), 3) for c in center))
        prim = arc.get('primitive', 'arc')
        axis_code = repr(arc.get('axis', 'z'))
        angle_code = repr(round(float(arc['angle']), 1))
        if prim == 'push_arc':
            press = round(float(arc.get('press', 0.03)), 3)
            tilt = round(float(arc.get('tilt', 25)), 1)
            lines.append(f"pending_ops.append(('push_arc', {center_code}, {angle_code}, {axis_code}, {press!r}, {tilt!r}))")
        else:
            fb_exprs = []
            if stage.get('poses'):
                raw_poses = stage['poses']
                fb_idx = simplify(raw_poses, stage.get('position_tolerance', .010), stage.get('angle_tolerance', 4.5))
                if anchor_expr and not _is_zero_literal(anchor_expr) and anchor_expr != 'robot.state().at':
                    for k in fb_idx:
                        p = raw_poses[k]
                        off = tuple(round(v - r, 3) for v, r in zip(p[1:4], demo_ref))
                        ang = tuple(round(v, 1) for v in p[4:])
                        fb_exprs.append(f"('goto', {_format_offset_point('anchor', off)}, {ang!r}, {spd_repr}, 0, 0)")
            fb_list_code = "[" + ", ".join(fb_exprs) + "]"
            lines.append(f"pending_ops.append(('arc', {center_code}, {angle_code}, {axis_code}, {spd_repr}, {fb_list_code}))")
        lines.append("if advance_queue():")
        lines.append("    print('STATE', robot.state())")
        lines.append("    robot.look(['right', 'wrist'])")
        meta = {'stage': stage['name'], 'primitive': prim, 'arc': arc,
                'input_poses': len(stage.get('poses', [])), 'output_poses': 1}
        return lines, meta

    poses = stage['poses']
    must_keep = {0, len(poses) - 1} | {
        i for i, p in enumerate(poses)
        if p[0] in stage.get('keep_times', []) or p[0] in overdrive_times
    }
    t_pos_tol = float(stage.get('transit_pos_tol') or 0.0)
    t_ang_tol = float(stage.get('transit_ang_tol') or 0.0)
    p_tol = float(stage.get('position_tolerance', .008))
    a_tol = float(stage.get('angle_tolerance', 4.))
    if t_pos_tol > p_tol and len(poses) > 12:
        split_k = len(poses) - 9
        pre_chosen = set(simplify(poses[:split_k + 1], t_pos_tol, max(t_ang_tol, a_tol)))
        tail_chosen = {split_k + j for j in simplify(poses[split_k:], p_tol, a_tol)}
        raw_chosen = sorted(pre_chosen | tail_chosen | must_keep)
    else:
        raw_chosen = sorted(set(simplify(poses, p_tol, a_tol)) | must_keep)

    chosen = []
    tail_guard = max(0, len(poses) - 6) if bool(stage.get('precision_tail', False)) else len(poses)
    for k in raw_chosen:
        if not chosen or k in must_keep or k >= tail_guard:
            chosen.append(k)
            continue
        prev_p = poses[chosen[-1]]
        cur_p = poses[k]
        dp = math.sqrt(sum((float(cur_p[j]) - float(prev_p[j])) ** 2 for j in (1, 2, 3)))
        da = max(abs(((float(cur_p[j]) - float(prev_p[j]) + 180.0) % 360.0) - 180.0) for j in (4, 5, 6))
        if dp >= 0.018 or da >= 5.0:
            chosen.append(k)

    max_wps = stage.get('max_waypoints')
    if max_wps and len(chosen) > int(max_wps):
        optional = [i for i in chosen if i not in must_keep]
        budget = max(0, int(max_wps) - len(must_keep))
        if budget <= 0:
            chosen = sorted(must_keep)
        elif optional:
            stride = max(1, math.ceil(len(optional) / budget))
            chosen = sorted(must_keep | set(optional[::stride]))

    duration = poses[-1][0] - stage.get('start_time', 0)
    if duration <= 0:
        raise ValueError('Segment duration must be positive')

    demo_anchor = stage.get('demo_anchor', [0.0, 0.0, 0.0])
    demo_start = stage.get('demo_start', demo_anchor)

    holding_seg = bool(stage.get('holding', False))

    def _pose_role_and_spd(p, rank_idx):
        if p[0] in overdrive_times:
            return 2, "0.05"
        if contact_press:
            return 1, spd_repr
        if holding_seg and spd_repr == "None" and rank_idx < 2:
            return 0, "0.12"
        return 0, spd_repr

    op_exprs = []
    if anchor_expr and not _is_zero_literal(anchor_expr) and anchor_expr != 'robot.state().at':
        lines.append(f"anchor = {anchor_expr}")
        for r_idx, k in enumerate(chosen):
            p = poses[k]
            c_role, p_spd = _pose_role_and_spd(p, r_idx)
            offset = tuple(round(v - ref, 3) for v, ref in zip(p[1:4], demo_anchor))
            angles = tuple(round(v, 1) for v in p[4:])
            pt_code = _format_offset_point('anchor', offset)
            op_exprs.append(f"    ('goto', {pt_code}, {angles!r}, {p_spd}, {c_role!r}, 0),")
    elif anchor_expr == 'robot.state().at':
        lines.append("origin_at = robot.state().at")
        for r_idx, k in enumerate(chosen):
            p = poses[k]
            c_role, p_spd = _pose_role_and_spd(p, r_idx)
            offset = tuple(round(v - ref, 3) for v, ref in zip(p[1:4], demo_start))
            angles = tuple(round(v, 1) for v in p[4:])
            pt_code = _format_offset_point('origin_at', offset)
            op_exprs.append(f"    ('goto', {pt_code}, {angles!r}, {p_spd}, {c_role!r}, 0),")
    else:
        lit_anchor = (0.0, 0.0, 0.0) if _is_zero_literal(anchor_expr) else tuple(float(v) for v in ast.literal_eval(str(anchor_expr)))
        for r_idx, k in enumerate(chosen):
            p = poses[k]
            c_role, p_spd = _pose_role_and_spd(p, r_idx)
            pt = tuple(round(v - ref + live, 3) for v, ref, live in zip(p[1:4], demo_anchor, lit_anchor))
            angles = tuple(round(v, 1) for v in p[4:])
            op_exprs.append(f"    ('goto', {pt!r}, {angles!r}, {p_spd}, {c_role!r}, 0),")

    lines.append("pending_ops.extend([")
    lines.extend(op_exprs)
    lines.append("])")
    lines.append("if advance_queue():")
    lines.append("    print('STATE', robot.state())")
    lines.append("    robot.look(['right', 'wrist'])")

    meta = {'stage': stage['name'], 'primitive': 'contact_goto' if contact_press else 'goto',
            'input_poses': len(poses), 'output_poses': len(chosen), 'retained_indices': chosen}
    return lines, meta


def _emit_motion_block(stage):
    """Legacy non-queued motion emitter preserved for backward unit-test compatibility."""
    lines = []
    meta = {}
    anchor_expr = stage.get('anchor_expression')
    contact_press = bool(stage.get('contact_press', False))
    speed = stage.get('speed')
    speed_kw = f", speed={round(float(speed), 3)!r}" if speed is not None else ""

    arc = stage.get('arc')
    if arc is None and stage.get('allow_arc') and stage.get('poses'):
        arc = fit_hinge_arc(
            stage['poses'],
            holding=bool(stage.get('holding', True)),
            min_angle_deg=float(stage.get('min_arc_angle_deg', 15.0)),
            max_radial_error=float(stage.get('max_arc_radial_error', 0.014)),
        )

    if arc is not None:
        demo_ref = stage.get('demo_anchor') or stage.get('demo_start') or (0.0, 0.0, 0.0)
        center = arc['center']
        if anchor_expr and not _is_zero_literal(anchor_expr) and anchor_expr != 'robot.state().at':
            lines.append(f"anchor = {anchor_expr}")
            offset = tuple(round(c - r, 3) for c, r in zip(center, demo_ref))
            center_code = _format_offset_point('anchor', offset)
        elif anchor_expr == 'robot.state().at' and stage.get('demo_start') is not None:
            lines.append("origin_at = robot.state().at")
            offset = tuple(round(c - r, 3) for c, r in zip(center, stage['demo_start']))
            center_code = _format_offset_point('origin_at', offset)
        else:
            center_code = repr(tuple(round(float(c), 3) for c in center))
        prim = arc.get('primitive', 'arc')
        axis_code = repr(arc.get('axis', 'z'))
        angle_code = repr(round(float(arc['angle']), 1))
        lines.append("s0 = robot.state()")
        if prim == 'push_arc':
            press = round(float(arc.get('press', 0.03)), 3)
            tilt = round(float(arc.get('tilt', 25)), 1)
            lines.append(f"arc_res = robot.push_arc({center_code}, {angle_code}, axis={axis_code}, press={press!r}, tilt={tilt!r})")
            lines.append("print('PUSH_ARC', arc_res)")
            lines.append("if getattr(arc_res, 'stop', 'angle') not in ('angle', 'stalled'):")
            lines.append("    print('OBSERVATION_REQUIRED', arc_res, robot.state())")
            lines.append("    robot.look(['right', 'wrist'])")
            lines.append("    _stage_ok = False")
        else:
            lines.append(f"arc_res = robot.arc({center_code}, {angle_code}, axis={axis_code}{speed_kw})")
            lines.append("print('ARC', arc_res)")
            lines.append("assert arc_res.ok, 'Arc incomplete; inspect before continuing'")
            lines.append("s1 = robot.state()")
            lines.append("obs_req = getattr(arc_res, 'observation_required', None)")
            lines.append("if obs_req is None:")
            lines.append("    obs_req = bool(getattr(arc_res, 'notes', ()))")
            lines.append("if obs_req or (getattr(s0, 'holding', False) and (not getattr(s1, 'holding', False) or abs(getattr(s1, 'width_m', 0.0) - getattr(s0, 'width_m', 0.0)) >= 0.003)):")
            lines.append("    print('OBSERVATION_REQUIRED', arc_res, s1)")
            lines.append("    robot.look(['right', 'wrist'])")
            lines.append("    _motion_pause = {'at': getattr(s1, 'at', None)}")
            lines.append("    _stage_ok = False")
        meta = {'stage': stage['name'], 'primitive': prim, 'arc': arc,
                'input_poses': len(stage.get('poses', [])), 'output_poses': 1}
        return lines, meta

    poses = stage['poses']
    chosen = simplify(poses, stage.get('position_tolerance', .008), stage.get('angle_tolerance', 4.))
    chosen = sorted(set(chosen) | {i for i, p in enumerate(poses) if p[0] in stage.get('keep_times', [])})
    duration = poses[-1][0] - stage.get('start_time', 0)
    if duration <= 0:
        raise ValueError('Segment duration must be positive')

    demo_anchor = stage.get('demo_anchor', [0.0, 0.0, 0.0])
    demo_start = stage.get('demo_start', demo_anchor)

    waypoint_exprs = []
    if anchor_expr and not _is_zero_literal(anchor_expr) and anchor_expr != 'robot.state().at':
        lines.append(f"anchor = {anchor_expr}")
        for k in chosen:
            p = poses[k]
            if not 0 <= (p[0] - stage.get('start_time', 0)) / duration <= 1:
                raise ValueError('Pose outside stage interval')
            offset = tuple(round(v - ref, 3) for v, ref in zip(p[1:4], demo_anchor))
            angles = tuple(round(v, 1) for v in p[4:])
            waypoint_exprs.append(f"    ({_format_offset_point('anchor', offset)}, {angles!r}),")
    elif anchor_expr == 'robot.state().at':
        lines.append("origin_at = robot.state().at")
        for k in chosen:
            p = poses[k]
            if not 0 <= (p[0] - stage.get('start_time', 0)) / duration <= 1:
                raise ValueError('Pose outside stage interval')
            offset = tuple(round(v - ref, 3) for v, ref in zip(p[1:4], demo_start))
            angles = tuple(round(v, 1) for v in p[4:])
            waypoint_exprs.append(f"    ({_format_offset_point('origin_at', offset)}, {angles!r}),")
    else:
        lit_anchor = (0.0, 0.0, 0.0) if _is_zero_literal(anchor_expr) else tuple(float(v) for v in ast.literal_eval(str(anchor_expr)))
        for k in chosen:
            p = poses[k]
            if not 0 <= (p[0] - stage.get('start_time', 0)) / duration <= 1:
                raise ValueError('Pose outside stage interval')
            pt = tuple(round(v - ref + live, 3) for v, ref, live in zip(p[1:4], demo_anchor, lit_anchor))
            angles = tuple(round(v, 1) for v in p[4:])
            waypoint_exprs.append(f"    ({pt!r}, {angles!r}),")

    lines.append("s0 = robot.state()")
    lines.append("waypoints = [")
    lines.extend(waypoint_exprs)
    lines.append("]")
    lines.append("for idx, (pt, ang) in enumerate(waypoints):")
    lines.append(f"    res = robot.goto(pt, pitch=ang[0], yaw=ang[1], roll=ang[2]{speed_kw})")
    lines.append("    print('MOVE', res)")
    if contact_press:
        lines.append("    if not res.ok:")
        lines.append("        if idx == len(waypoints) - 1 and getattr(res, 'blocked', False) and not getattr(s0, 'holding', False):")
        lines.append("            print('CONTACT_REACHED', res)")
        lines.append("            break")
        lines.append("        raise RuntimeError('Move incomplete before contact target; inspect before continuing')")
    else:
        lines.append("    if not res.ok:")
        lines.append("        raise RuntimeError('Move incomplete; inspect before continuing')")
    lines.append("    s1 = robot.state()")
    lines.append("    obs_req = getattr(res, 'observation_required', None)")
    lines.append("    if obs_req is None:")
    lines.append("        obs_req = bool(getattr(res, 'notes', ()))")
    if contact_press:
        lines.append("    if not getattr(s0, 'holding', False) and idx == len(waypoints) - 1:")
        lines.append("        obs_req = False")
    lines.append("    if obs_req or (getattr(s0, 'holding', False) and (not getattr(s1, 'holding', False) or abs(getattr(s1, 'width_m', 0.0) - getattr(s0, 'width_m', 0.0)) >= 0.003)):")
    lines.append("        print('OBSERVATION_REQUIRED', res, s1)")
    lines.append("        robot.look(['right', 'wrist'])")
    lines.append("        _motion_pause = {'at': getattr(s1, 'at', None)}")
    lines.append("        _stage_ok = False")
    lines.append("        break")
    lines.append("    s0 = s1")

    meta = {'stage': stage['name'], 'primitive': 'contact_goto' if contact_press else 'goto',
            'input_poses': len(poses), 'output_poses': len(chosen), 'retained_indices': chosen}
    return lines, meta


def compile_plan(plan):
    use_queue = bool(plan.get('use_pending_queue', False))
    cells = []
    report = []
    allowed = set()
    for index, stage in enumerate(plan['stages']):
        name = stage['name']
        if not name or name in allowed:
            raise ValueError('Stage names must be unique')
        allowed.add(name)
        body = []
        if use_queue:
            if index == 0:
                body.extend(QUEUE_HELPER_LINES)
            body.extend(stage.get('before', []))
            if stage.get('grasp_op'):
                grasp_lines, stage_report = _emit_queued_grasp_block(stage)
                body.extend(grasp_lines)
                report.append(stage_report)
            elif stage.get('poses') or stage.get('arc'):
                motion_lines, stage_report = _emit_queued_motion_block(stage)
                body.extend(motion_lines)
                report.append(stage_report)
            else:
                body.extend(stage.get('after', []))
        else:
            if index == 0:
                body += ['_stage_ok = True', '_motion_pause = None']
            if stage.get('resume_after_observation') == 'optional':
                body += [
                    'assert _stage_ok or _motion_pause is not None, "Unhandled failure needs an observation stage"',
                    '_motion_pause = None',
                    '_stage_ok = True',
                ]
            elif stage.get('resume_after_observation'):
                body += [
                    'assert _motion_pause is not None, "Expected a pending observation boundary"',
                    '_motion_pause = None',
                    '_stage_ok = True',
                ]
            if not stage.get('observe_after_failure'):
                body += ['assert _stage_ok, "Previous stage did not complete; do not continue blindly"']

            body.extend(stage.get('before', []))
            if stage.get('poses') or stage.get('arc'):
                motion_lines, stage_report = _emit_motion_block(stage)
                body.extend(motion_lines)
                report.append(stage_report)
                if stage.get('after'):
                    body.append('if _stage_ok:')
                    body.extend('    ' + line for text in stage['after'] for line in text.splitlines())
            else:
                body.extend(stage.get('after', []))
        cells.append('# %%\n# Stage: ' + name + '\n' + '\n'.join(body))
    return '\n\n'.join(cells) + '\n', {
        'stages': report,
        'position_decimals': 3,
        'angle_decimals': 1,
        'scaffolding_free': True,
        'parameters': 'Public visual/state anchors with compile-time relative offsets; no offline demo_start/demo_anchor helpers in target code.',
        'native_validation_required': True,
        'generalization_measured': False,
    }
