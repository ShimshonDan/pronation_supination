# агрегирует отчеты для последующей работы классификации
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path("../../ps_results")         # где лежат подпапки с отчётами
OUT_DIR = Path("./cluster_results") # куда сохранить агрегаты
OUT_CSV = OUT_DIR / "features.csv"

# параметры для Latency (если есть angles.csv)
ROLL_WIN_S = 0.5        # окно для локальной амплитуды (сек)
LAT_BASE_FRAC = 0.10    # первые 10% для оценки базовой амплитуды
LAT_DROP = 0.10         # считаем спадом < (1 - 0.10) * baseline
LAT_MIN_S = 0.5         # требуемая длительность снижения (сек)

def _estimate_fps(t: np.ndarray) -> float:
    if len(t) < 2: return 30.0
    dt = np.diff(t)
    dt = dt[dt > 0]
    return float(1.0 / np.median(dt)) if len(dt) else 30.0

def _rolling_amp(angle_s: np.ndarray, fps: float, win_s: float) -> np.ndarray:
    w = max(3, int(round(win_s * fps)) | 1)
    pad = w // 2
    xr = np.pad(angle_s, (pad, pad), mode="reflect")
    amp = np.empty_like(angle_s)
    for i in range(len(angle_s)):
        seg = xr[i:i + w]
        amp[i] = 2.0 * np.std(seg)
    return amp

def _latency_from_angles(angles_csv: Path) -> Tuple[Optional[float], Optional[float]]:
    """
    Возвращает (Amp_max, Latency_s).
    Amp_max — max(|angle_smooth_deg|) если колонка есть, иначе |angle_deg|.
    Latency — первая устойчивая точка падения локальной амплитуды ниже 90% baseline (см. константы).
    """
    try:
        df = pd.read_csv(angles_csv)
    except Exception:
        return None, None

    # время
    if "time_s" not in df.columns:
        return None, None
    t = df["time_s"].values.astype(float)
    if len(t) == 0:
        return None, None

    # угол
    if "angle_smooth_deg" in df.columns:
        ang = df["angle_smooth_deg"].values.astype(float)
    elif "angle_deg" in df.columns:
        ang = df["angle_deg"].values.astype(float)
    else:
        return None, None

    amp_max = float(np.nanmax(np.abs(ang))) if len(ang) else None
    fps = _estimate_fps(t)
    amp = _rolling_amp(ang, fps, ROLL_WIN_S)

    # baseline по первым LAT_BASE_FRAC от длительности (но не менее 1 сек)
    n = len(amp)
    n_base = max(int(round(max(LAT_BASE_FRAC * n, fps * 1.0))), 3)
    if n_base >= n:
        return amp_max, None
    baseline = float(np.nanmean(amp[:n_base]))
    thresh = (1.0 - LAT_DROP) * baseline

    # ищем первую "устойчивую" область падения ниже порога на ≥ LAT_MIN_S
    min_len = max(1, int(round(LAT_MIN_S * fps)))
    below = amp < thresh
    i = 0
    latency_s = None
    while i < len(below):
        if below[i]:
            j = i
            while j < len(below) and below[j]:
                j += 1
            if (j - i) >= min_len:
                latency_s = float(t[i])
                break
            i = j
        else:
            i += 1

    return amp_max, latency_s

def collect_reports(root: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for rep in root.rglob("rhythmicity_report.json"):
        try:
            with open(rep, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        video_stem = rep.parent.name
        meta = data.get("meta", {})
        gm = data.get("global_metrics", {})
        pauses = gm.get("pauses", {}) if isinstance(gm.get("pauses"), dict) else {}

        seg = data.get("segment_metrics", {})
        seg_start = seg.get("start", {}) if isinstance(seg.get("start"), dict) else {}
        seg_mid   = seg.get("middle", {}) if isinstance(seg.get("middle"), dict) else {}
        seg_end   = seg.get("end", {}) if isinstance(seg.get("end"), dict) else {}

        # дополнительные из angles.csv, если есть
        angles_csv = rep.parent / "angles.csv"
        amp_max, latency_s = _latency_from_angles(angles_csv) if angles_csv.exists() else (None, None)

        row = {
            "video": video_stem,
            # базовые
            "duration_s": meta.get("duration_s"),
            "fps_est": meta.get("fps_est"),
            "cadence_hz": gm.get("cadence_hz"),
            "period_cv": gm.get("period_cv"),
            "rhythmicity_index": gm.get("rhythmicity_index"),
            "smoothness_index": gm.get("smoothness_index"),
            "pauses_num": pauses.get("num_pauses"),
            "pauses_total_s": pauses.get("total_pause_s"),
            "pauses_ratio": pauses.get("pause_ratio"),
            "mean_amp_deg": gm.get("mean_amp_deg"),
            "amp_trend_deg_per_min": gm.get("amp_trend_slope_deg_per_min"),
            "amp_drop_frac_1to3": gm.get("amp_drop_frac_1to3"),
            # сегменты
            "start_period_cv": seg_start.get("period_cv"),
            "start_amp_deg_mean": seg_start.get("amp_deg_mean"),
            "mid_period_cv": seg_mid.get("period_cv"),
            "mid_amp_deg_mean": seg_mid.get("amp_deg_mean"),
            "end_period_cv": seg_end.get("period_cv"),
            "end_amp_deg_mean": seg_end.get("amp_deg_mean"),
            # доп-метрики из углового ряда:
            "amp_max_deg": amp_max,
            "latency_s": latency_s,
        }
        rows.append(row)

    return pd.DataFrame(rows)

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not ROOT.exists():
        print(f"[ERROR] Not found: {ROOT.resolve()}")
        return

    df = collect_reports(ROOT)
    if df.empty:
        print(f"[ERROR] No rhythmicity_report.json found under {ROOT.resolve()}")
        return

    # аккуратно упорядочим столбцы
    cols = [
        "video", "duration_s", "fps_est",
        "cadence_hz", "period_cv", "rhythmicity_index", "smoothness_index",
        "pauses_num", "pauses_total_s", "pauses_ratio",
        "mean_amp_deg", "amp_trend_deg_per_min", "amp_drop_frac_1to3",
        "start_period_cv", "start_amp_deg_mean",
        "mid_period_cv", "mid_amp_deg_mean",
        "end_period_cv", "end_amp_deg_mean",
        "amp_max_deg", "latency_s",
    ]
    # оставим только существующие
    cols = [c for c in cols if c in df.columns]
    df = df[cols].sort_values("video").reset_index(drop=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # короткая сводка
    n = len(df)
    n_with_latency = df["latency_s"].notna().sum() if "latency_s" in df.columns else 0
    n_with_ampmax = df["amp_max_deg"].notna().sum() if "amp_max_deg" in df.columns else 0

    print("Saved:", OUT_CSV.resolve())
    print(f"Rows: {n} | with Amp_max: {n_with_ampmax} | with Latency: {n_with_latency}")
    if "cadence_hz" in df.columns and "mean_amp_deg" in df.columns:
        print("Quick stats (mean±std):")
        print("  cadence_hz:", f"{df['cadence_hz'].mean():.2f} ± {df['cadence_hz'].std():.2f}")
        print("  mean_amp_deg:", f"{df['mean_amp_deg'].mean():.1f} ± {df['mean_amp_deg'].std():.1f}")
        if "pauses_ratio" in df.columns:
            print("  pauses_ratio:", f"{df['pauses_ratio'].mean():.3f}")

if __name__ == "__main__":
    main()