from typing import Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import json
import logging

from .config import (
    SAVE_PLOTS, WIN_MED_S, WIN_AVG_S, PAUSE_VEL_DEG_S, PAUSE_MIN_MS, MIN_AMP_DEG,
    MIN_AMP_DEG_MEAN, MAX_CV_PERIOD, MIN_SMOOTH_IDX, MAX_PAUSE_RATIO, FATIGUE_DROP_PCT,
    USE_SIGN_FROM_DEPTH, LATENCY_HOLD_S
)

def _angle_deg_global(vx: float, vy: float) -> float:
    """
    Вычисляет угол (в градусах) вектора в системе координат изображения.

    Args:
    - vx - float - горизонтальная составляющая вектора
    - vy - float - вертикальная составляющая вектора

    Returns:
    - угол - float - Геометрический угол между (vx, vy) и осью X против часовой стрелки; диапазон [-180, 180] градусов.
        
    """
    return float(np.degrees(np.arctan2(vy, vx)))

def _sign_from_depth(lms: Dict[str, dict]) -> Optional[int]:
    """
    Определяет знак движения по относительной глубине большого пальца и мизинца. 
    MediaPipe z обычно отрицательная, когда ближе к камере. +1 если thumb_tip ближе, чем pinky_tip (tz < pz), иначе -1.

    Args:
    - lms - Dict[str, dict] - параметр функции

    Returns:
    - sign - Optional[int] - +1, если большой палец ближе к камере, −1 — если мизинец ближе; 
    - None при отсутствии данных глубины.

    """
    try:
        tz = lms.get("thumb_tip", {}).get("z", None)
        pz = lms.get("pinky_tip", {}).get("z", None)
        if tz is None or pz is None:
            return None
        return +1 if float(tz) < float(pz) else -1
    except Exception:
        return None

def _moving_mean(x: np.ndarray, win: int) -> np.ndarray:
    """Считает скользящее среднее по окну с зеркальным дополнением краёв.

    Args:
    - x - np.ndarray - временной ряд значений
    - win - int - размер окна, сэмплы (>0)

    Returns:
    - y - np.ndarray - Сигнал той же длины после сглаживания скользящим средним по окну win.

    """
    if win <= 1 or len(x) == 0:
        return x.astype(float)
    k = np.ones(win, dtype=float) / win
    pad = win // 2
    xp = np.pad(x.astype(float), (pad, pad), mode="edge")
    return np.convolve(xp, k, mode="valid")

def _latency_onset_time(t: np.ndarray, amp_loc: np.ndarray, fps: float,
                        base_frac_drop: float = FATIGUE_DROP_PCT,
                        hold_s: float = LATENCY_HOLD_S) -> Optional[float]:
    """Определяет латентность начала утомления по устойчивому падению локальной амплитуды ниже порога.
        Первый момент, когда сглаженная локальная амплитуда стабильно < (1-drop)*базы ≥hold_s.
        Args:
        - t - np.ndarray - временные метки, сек
        - amp_loc - np.ndarray - параметр функции
        - fps - float - параметр функции
        - base_frac_drop - float - параметр функции
        - hold_s - float - параметр функции

        Returns:
        - t_onset - Optional[float] - Время (сек) начала устойчивого падения амплитуды ниже 
            base_amp·drop_frac длительностью не меньше min_duration_s; 
        - None, если не найдено.
        """
    if len(amp_loc) < 3:
        return None
    n = len(amp_loc)
    a = n // 3
    if a < 3:
        return None
    A_base = float(np.mean(amp_loc[:a]))
    thr = A_base * (1.0 - base_frac_drop)

    win = max(3, int(round(0.5 * fps)) | 1)
    amp_sm = _moving_mean(amp_loc, win)

    need = max(1, int(round(hold_s * fps)))
    below = amp_sm < thr
    i = 0
    while i < n:
        if below[i]:
            j = i
            while j < n and below[j]:
                j += 1
            if (j - i) >= need:
                return float(t[i])
            i = j
        else:
            i += 1
    return None

def analyze_to_files(data: Dict[str, object], out_dir: Path) -> Dict[str, object]:
    """Строит ритмический отчёт из кадров: углы, частота, паузы, плавность, 
        амплитуда и метрики утомления; сохраняет CSV/JSON/PNG.

        Args:
        - data - Dict[str, object] - параметр функции
        - out_dir - Path - каталог вывода

        Returns:
        - report - Dict[str, object] - Словарь с ключами 'global_metrics', 'segment_metrics', 'pauses', 
                                        а также путями 'angles_csv', 'report_json' и опц. 'plot_png'.

        Exception:
        - RuntimeError - когда нарушены предусловия или входные данные некорректны
    """
    alog = logging.getLogger("ps.analyzer")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_angles_csv = out_dir / "angles.csv"
    out_json = out_dir / "rhythmicity_report.json"
    out_png = (out_dir / "report.png") if SAVE_PLOTS else None
    alog.info("analyze start → %s", str(out_dir))

    frames = data["frames"]

    # t и поперечная ось кисти V (pinky->index)
    times: List[float] = []
    V: List[Tuple[float, float]] = []
    signs: List[Optional[int]] = []

    for fr in frames:
        t = float(fr["time_ms"]) * 1e-3
        lms = fr.get("landmarks", {})
        if not ("index_mcp" in lms and "pinky_mcp" in lms):
            continue
        ix = float(lms["index_mcp"]["x"]); iy = float(lms["index_mcp"]["y"])
        px = float(lms["pinky_mcp"]["x"]); py = float(lms["pinky_mcp"]["y"])
        vx, vy = (ix - px), (iy - py)  # pinky→index
        times.append(t)
        V.append((vx, vy))
        signs.append(_sign_from_depth(lms) if USE_SIGN_FROM_DEPTH else None)

    t = np.asarray(times, dtype=float)
    if len(t) == 0:
        alog.error("No valid frames for analysis (missing index_mcp/pinky_mcp).")
        raise RuntimeError("No valid frames for analysis.")

    # fps
    dt = np.diff(t); dt = dt[dt > 0]
    fps = float(1.0 / np.median(dt)) if len(dt) else 30.0

    # угол в градусах
    ang = np.array([_angle_deg_global(vx, vy) for (vx, vy) in V], dtype=float)

    # опциональный знак по глубине
    if USE_SIGN_FROM_DEPTH:
        for i, sgn in enumerate(signs):
            if sgn is not None:
                ang[i] = sgn * abs(ang[i])

    # сглаживание: медианный тренд + скользящее среднее
    w_med = max(3, int(round(WIN_MED_S * fps)) | 1)
    w_avg = max(3, int(round(WIN_AVG_S * fps)) | 1)
    pad = w_med // 2
    xr = np.pad(ang, (pad, pad), mode="reflect")
    trend = np.empty_like(ang)
    for i in range(len(ang)):
        trend[i] = np.median(xr[i:i + w_med])
    detr = ang - trend
    k = np.ones(w_avg) / w_avg
    detr_pad = np.pad(detr, (w_avg // 2, w_avg // 2), mode="edge")
    ang_s = np.convolve(detr_pad, k, mode="valid")

    # сохранить углы
    try:
        df = pd.DataFrame({"time_s": t, "angle_deg": ang, "angle_smooth_deg": ang_s})
        df.to_csv(out_angles_csv, index=False)
    except Exception as e:
        alog.exception("failed to save angles csv: %s", e)

    # скорость и рывок
    if len(ang_s) < 2:
        alog.error("Too few frames for metrics (len(ang_s) < 2).")
        raise RuntimeError("Too few frames for metrics.")
    dt = np.diff(t)
    dt[dt == 0] = np.median(dt[dt > 0]) if np.any(dt > 0) else 1/30
    vel = np.zeros_like(ang_s)
    vel[1:] = np.diff(ang_s) / dt
    vel[0] = vel[1]
    jerk = np.zeros_like(ang_s)
    jerk[1:] = np.diff(vel) / dt
    jerk[0] = jerk[1]

    # пики
    N = len(ang_s)
    min_dist = max(3, int(round(0.25 * fps)))
    amp_est = np.percentile(np.abs(ang_s), 90)
    prom = max(2.0, 0.2 * max(MIN_AMP_DEG, amp_est))
    peaks = []
    last = -min_dist
    for i in range(1, N - 1):
        if ang_s[i] > ang_s[i-1] and ang_s[i] >= ang_s[i+1]:
            left_min = ang_s[max(0, i - min_dist):i].min() if i - min_dist > 0 else ang_s[:i+1].min()
            right_min = ang_s[i+1:min(N, i+1 + min_dist)].min() if i + 1 + min_dist < N else ang_s[i:].min()
            prom_i = ang_s[i] - max(left_min, right_min)
            if prom_i >= prom and (i - last) >= min_dist:
                peaks.append(i); last = i

    cadence_hz = None; period_cv = None; mean_period_s = None
    if len(peaks) >= 2:
        per = np.diff(t[peaks])
        mean_period_s = float(np.mean(per))
        cadence_hz = float(1.0 / np.mean(per))
        period_cv = float(np.std(per) / (np.mean(per) + 1e-9))

    # паузы
    low = np.abs(vel) < PAUSE_VEL_DEG_S
    intervals = []
    if np.any(low):
        min_len = max(1, int(round(PAUSE_MIN_MS * 1e-3 / np.median(np.diff(t))))) if len(t) > 1 else 1
        i = 0
        while i < len(low):
            if low[i]:
                j = i
                while j < len(low) and low[j]:
                    j += 1
                if (j - i) >= min_len:
                    intervals.append((float(t[i]), float(t[j-1])))
                i = j
            else:
                i += 1
    total_pause = sum((b - a) for a, b in intervals)
    duration = float(t[-1] - t[0]) if len(t) else 0.0
    pause_ratio = float(total_pause / duration) if duration > 0 else 0.0
    freeze_max_s = float(max((b - a) for (a, b) in intervals)) if intervals else 0.0

    # плавность
    v_rms = float(np.sqrt(np.mean(vel**2))) if len(vel) else 0.0
    j_rms = float(np.sqrt(np.mean(jerk**2))) if len(jerk) else 0.0
    si = float(1.0 / (1.0 + (j_rms / (abs(v_rms) + 1e-6)))) if v_rms > 0 else 0.0

    # локальная амплитуда
    w = max(3, int(round(0.5 * fps)) | 1)
    pad = w // 2
    xr2 = np.pad(ang_s, (pad, pad), mode="reflect")
    amp_loc = np.empty_like(ang_s)
    for i in range(len(ang_s)):
        amp_loc[i] = 2.0 * np.std(xr2[i:i + w])

    tt = t - t[0]
    A = np.vstack([tt, np.ones_like(tt)]).T
    slope, intercept = np.linalg.lstsq(A, amp_loc, rcond=None)[0]
    slope_per_min = float(slope * 60.0)
    a = len(amp_loc) // 3; b = 2 * len(amp_loc) // 3
    a1 = float(np.mean(amp_loc[:a])) if a >= 1 else None
    a3 = float(np.mean(amp_loc[b:])) if len(amp_loc) - b >= 1 else None
    drop_frac = None
    if a1 and a3 is not None and a1 > 1e-6:
        drop_frac = float((a1 - a3) / a1)

    amp_max_deg = float(np.percentile(np.abs(ang_s), 95))
    latency_s = _latency_onset_time(t, amp_loc, fps, FATIGUE_DROP_PCT, LATENCY_HOLD_S)

    # сегменты
    def seg_idx(N: int):
        a = N // 3; b = 2 * N // 3
        return slice(0, a), slice(a, b), slice(b, N)

    segs = {}
    s1, s2, s3 = seg_idx(len(ang_s))
    for name, sl in zip(["start", "middle", "end"], [s1, s2, s3]):
        xi = ang_s[sl]; ti = t[sl]
        if len(xi) < 3:
            segs[name] = {"frames": int(len(xi))}
            continue
        Ni = len(xi)
        min_dist_i = max(3, int(round(0.25 * fps)))
        amp_est_i = np.percentile(np.abs(xi), 90)
        prom_i_thr = max(2.0, 0.2 * max(MIN_AMP_DEG, amp_est_i))
        pks = []
        last = -min_dist_i
        for i2 in range(1, Ni - 1):
            if xi[i2] > xi[i2-1] and xi[i2] >= xi[i2+1]:
                left_min = xi[max(0, i2 - min_dist_i):i2].min() if i2 - min_dist_i > 0 else xi[:i2+1].min()
                right_min = xi[i2+1:min(Ni, i2 + 1 + min_dist_i)].min() if i2 + 1 + min_dist_i < Ni else xi[i2:].min()
                prom_i = xi[i2] - max(left_min, right_min)
                if prom_i >= prom_i_thr and (i2 - last) >= min_dist_i:
                    pks.append(i2); last = i2
        seg_cadence_hz = None; seg_period_cv = None
        if len(pks) >= 2:
            per = np.diff(ti[pks])
            seg_cadence_hz = float(1.0 / np.mean(per))
            seg_period_cv = float(np.std(per) / (np.mean(per) + 1e-9))
        segs[name] = {
            "frames": int(len(xi)),
            "cadence_hz": seg_cadence_hz,
            "period_cv": seg_period_cv,
            "amp_deg_mean": float(np.mean(np.abs(xi))) if len(xi) else None,
        }

    periodicity = (1.0 / (1.0 + period_cv)) if (period_cv is not None) else None
    flags = {
        "rhythm":     (period_cv is not None and period_cv <= MAX_CV_PERIOD),
        "smoothness": (si >= MIN_SMOOTH_IDX),
        "pauses":     (pause_ratio <= MAX_PAUSE_RATIO),
        "amplitude":  (float(np.mean(np.abs(ang_s))) >= MIN_AMP_DEG_MEAN),
        "fatigue":    (drop_frac is None) or (drop_frac <= FATIGUE_DROP_PCT),
    }
    def seg_flag(m: dict) -> dict:
        ok_rhythm = (m.get("period_cv") is None) or (m.get("period_cv") <= MAX_CV_PERIOD)
        ok_amp = (m.get("amp_deg_mean") is None) or (m.get("amp_deg_mean") >= MIN_AMP_DEG_MEAN)
        return {"rhythm": ok_rhythm, "amplitude": ok_amp}
    seg_flags = {k: seg_flag(v) for k, v in segs.items()}

    report = {
        "meta": {
            "fps_est": fps,
            "n_frames": int(len(t)),
            "duration_s": float(t[-1] - t[0]) if len(t) else 0.0,
        },
        "global_metrics": {
            "cadence_hz": cadence_hz,
            "cadence_bpm": (float(cadence_hz * 60.0) if cadence_hz else None),
            "mean_period_s": mean_period_s,
            "period_cv": period_cv,
            "rhythmicity_index": (float(1.0 - period_cv) if period_cv is not None else None),
            "periodicity": periodicity,
            "smoothness_index": si,
            "pauses": {
                "num_pauses": len(intervals),
                "total_pause_s": total_pause,
                "pause_ratio": pause_ratio,
                "freeze_max_s": freeze_max_s,
                "intervals": intervals,
            },
            "mean_amp_deg": float(np.mean(np.abs(ang_s))),
            "amp_max_deg": amp_max_deg,
            "amp_trend_slope_deg_per_min": slope_per_min,
            "amp_drop_frac_1to3": drop_frac,
            "latency_fatigue_s": latency_s,
        },
        "segment_metrics": segs,
        "segment_flags": seg_flags,
        "flags_meet_spec": flags,
    }

    # запись файлов
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if out_png:
        try:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(10, 6))
            ax1 = fig.add_subplot(3,1,1)
            ax1.plot(t, ang, label="angle raw")
            ax1.plot(t, ang_s, label="angle smooth")
            ax1.set_ylabel("deg")
            ax1.legend()

            ax2 = fig.add_subplot(3,1,2)
            ax2.plot(t, vel, label="velocity")
            ax2.axhline(PAUSE_VEL_DEG_S, linestyle='--')
            ax2.axhline(-PAUSE_VEL_DEG_S, linestyle='--')
            ax2.set_ylabel("deg/s")
            ax2.legend()

            ax3 = fig.add_subplot(3,1,3)
            ax3.plot(t, amp_loc, label="local amp (p2p proxy)")
            ax3.set_xlabel("time, s")
            ax3.set_ylabel("deg")
            ax3.legend()

            fig.tight_layout()
            plt.savefig(out_png, dpi=150)
            plt.close(fig)
        except Exception as e:
            alog.exception("failed to save plot: %s", e)

    alog.info(
        "frames=%d fps=%.2f peaks=%d cadence=%sHz cv=%s smooth=%.3f pauses=%.2f%% amp_mean=%.1f amp_max=%.1f latency=%s",
        len(t), fps, len(peaks),
        f"{cadence_hz:.2f}" if cadence_hz is not None else "nan",
        f"{period_cv:.3f}" if period_cv is not None else "nan",
        si, pause_ratio*100.0, float(np.mean(np.abs(ang_s))), amp_max_deg,
        f"{latency_s:.2f}s" if latency_s is not None else "None"
    )

    return {
        "outputs": {
            "angles_csv": str(out_angles_csv),
            "report_json": str(out_json),
            "plot_png": (str(out_png) if out_png else None)
        },
        "metrics": report
    }
