from typing import Dict, Tuple, List
import numpy as np
import logging
from .config import (
    MIN_COVERAGE, MAX_GAP_FRAMES, MIN_DURATION_S, MIN_FPS, MIN_MOTION_DEG,
    MAX_FOREARM_JUMP_RATIO, FOREARM_JUMP_PX
)

def _angle_deg_from_vec(vx: float, vy: float) -> float:
    """Вычисляет угол (в градусах) вектора (vx, vy) относительно оси X против 
    часовой стрелки с использованием arctan2.
        
        Args:
            - vx - float - горизонтальная компонента вектора
            - vy - float - вертикальная компонента вектора
        
        Returns:
            - angle - float - угол в градусах в диапазоне [-180, 180]

        Exception:
            - TypeError - когда аргументы нечисловые или не приводимы к float"""
    
    return float(np.degrees(np.arctan2(vy, vx)))

def _estimate_fps_from_times(times_s: np.ndarray) -> float:
    if len(times_s) < 2:
        return 0.0
    dt = np.diff(times_s)
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else 0.0

def validate_extraction_dict(data: Dict[str, object]) -> Tuple[bool, Dict[str, object]]:
    """Оценивает кадровую частоту (FPS) по меткам времени: 
    берёт положительные интервалы между соседними метками и возвращает 1 / медиана(dt).
    При нехватке данных возвращает 0.0.

        Args:
            - times_s - np.ndarray - массив временных меток кадров в секундах 
            (допускаются нестрого монотонные ряды; используются только положительные интервалы)

        Returns:
            - fps - float - оценка частоты кадров; 
            - 0.0, если меньше двух меток или не осталось положительных интервалов

        Exception:
            - TypeError - когда вход не является массивом чисел (невозможно вычислить разности/медиану)"""
    
    vlog = logging.getLogger("ps.validator")

    frames = data.get("frames", [])
    if not frames:
        vlog.warning("validation FAILED: no_frames")
        return False, {"ok": False, "reasons": ["no_frames"]}

    times, has_lm, v_angles, rs, us = [], [], [], [], []
    for fr in frames:
        t = float(fr.get("time_ms", 0)) * 1e-3
        times.append(t)
        lms: Dict[str, dict] = fr.get("landmarks", {})
        fa: Dict[str, dict] = fr.get("forearm", {})
        ok = ("index_mcp" in lms and "pinky_mcp" in lms)
        has_lm.append(bool(ok))
        if ok:
            ix = lms["index_mcp"]["x"]; iy = lms["index_mcp"]["y"]
            px = lms["pinky_mcp"]["x"]; py = lms["pinky_mcp"]["y"]
            vx, vy = (px - ix), (py - iy)
            v_angles.append(_angle_deg_from_vec(vx, vy))
        else:
            v_angles.append(np.nan)
        if "radial_styloid" in fa and "ulnar_styloid" in fa:
            rs.append((float(fa["radial_styloid"]["x"]), float(fa["radial_styloid"]["y"])))
            us.append((float(fa["ulnar_styloid"]["x"]),  float(fa["ulnar_styloid"]["y"])))
        else:
            rs.append((np.nan, np.nan)); us.append((np.nan, np.nan))

    times = np.asarray(times, float)
    has_lm = np.asarray(has_lm, dtype=bool)
    v_angles = np.asarray(v_angles, float)
    rs = np.asarray(rs, float)
    us = np.asarray(us, float)

    duration = float(times[-1] - times[0]) if len(times) else 0.0
    fps_est = _estimate_fps_from_times(times)

    # coverage & max gap
    coverage = float(np.mean(has_lm)) if len(has_lm) else 0.0
    max_gap = 0; cur = 0
    for m in has_lm:
        if m: cur = 0
        else:
            cur += 1
            max_gap = max(max_gap, cur)

    # motion proxy
    x = v_angles[~np.isnan(v_angles)]
    mot = float(np.percentile(x, 90) - np.percentile(x, 10)) if len(x) >= 5 else 0.0

    # forearm jump ratio
    def _jump_ratio(arr: np.ndarray) -> float:
        if len(arr) <= 1: return 0.0
        dx = np.sqrt(np.sum(np.diff(arr, axis=0)**2, axis=1))
        if not np.any(np.isfinite(dx)): return 0.0
        valid = dx[np.isfinite(dx)]
        jumps = np.sum(valid > FOREARM_JUMP_PX)
        return float(jumps / max(1, len(valid)))
    fjr = float(max(_jump_ratio(rs), _jump_ratio(us)))

    reasons: List[str] = []
    if coverage < MIN_COVERAGE: reasons.append(f"low_coverage:{coverage:.2f}< {MIN_COVERAGE}")
    if max_gap > MAX_GAP_FRAMES: reasons.append(f"max_gap:{max_gap}> {MAX_GAP_FRAMES}")
    if duration < MIN_DURATION_S: reasons.append(f"short_duration:{duration:.2f}< {MIN_DURATION_S}")
    if fps_est < MIN_FPS: reasons.append(f"low_fps:{fps_est:.1f}< {MIN_FPS}")
    if mot < MIN_MOTION_DEG: reasons.append(f"low_motion_proxy:{mot:.1f}< {MIN_MOTION_DEG}")
    if fjr > MAX_FOREARM_JUMP_RATIO: reasons.append(f"forearm_jump_ratio:{fjr:.2f}> {MAX_FOREARM_JUMP_RATIO}")

    ok = len(reasons) == 0
    report = {
        "ok": ok,
        "metrics": {
            "duration_s": duration,
            "fps_est": fps_est,
            "coverage": coverage,
            "max_gap_frames": int(max_gap),
            "motion_proxy_deg": mot,
            "forearm_jump_ratio": fjr,
        },
        "reasons": reasons,
    }

    vlog.info("validation: duration=%.2fs fps=%.2f coverage=%.2f max_gap=%d motion=%.1f forearm_jump=%.2f",
              duration, fps_est, coverage, max_gap, mot, fjr)
    if not ok:
        vlog.warning("validation FAILED: %s", "; ".join(reasons))
    else:
        vlog.info("validation PASSED")
    return ok, report