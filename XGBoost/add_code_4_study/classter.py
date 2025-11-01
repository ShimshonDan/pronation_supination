from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

# preprocessing
from sklearn.preprocessing import RobustScaler, normalize
from sklearn.cluster import KMeans

# --------------------------
# CONFIG
# --------------------------
RESULTS_DIR = Path("./ps_results")
OUT_DIR     = Path("./cluster_results")
SEED        = 42
K           = 5  # число кластеров

# какие поля из rhythmicity_report.json берем в признаки
FEATURES = [
    # глобальные
    "cadence_hz",
    "period_cv",
    "rhythmicity_index",
    "smoothness_index",
    "pauses.total_pause_s",
    "pauses.pause_ratio",
    "mean_amp_deg",
    "amp_trend_slope_deg_per_min",
    "amp_drop_frac_1to3",
    # сегменты
    "segment_metrics.start.cadence_hz",
    "segment_metrics.start.period_cv",
    "segment_metrics.start.amp_deg_mean",
    "segment_metrics.middle.cadence_hz",
    "segment_metrics.middle.period_cv",
    "segment_metrics.middle.amp_deg_mean",
    "segment_metrics.end.cadence_hz",
    "segment_metrics.end.period_cv",
    "segment_metrics.end.amp_deg_mean",
]

# лог-преобразование (log1p) — только для неотрицательных и НЕ для знако-чувствительных
LOG1P_COLS = [
    "pauses.total_pause_s",
    "pauses.pause_ratio",
    "period_cv",
    "segment_metrics.start.period_cv",
    "segment_metrics.middle.period_cv",
    "segment_metrics.end.period_cv",
]
SIGN_SENSITIVE = [
    "amp_trend_slope_deg_per_min",
    "amp_drop_frac_1to3",
]

# --------------------------
# утилиты
# --------------------------
def _get_nested(d, dotted, default=np.nan):
    cur = d
    for k in dotted.split('.'):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def _load_all_reports(results_dir: Path, features: list[str]) -> pd.DataFrame:
    rows = []
    for root, _, files in os.walk(results_dir):
        for fn in files:
            if fn == "rhythmicity_report.json":
                p = Path(root) / fn
                try:
                    data = json.loads(Path(p).read_text(encoding="utf-8"))
                    vid = Path(root).name
                    row = {"video_id": vid, "path": str(p)}
                    for f in features:
                        row[f] = _get_nested(
                            data.get("global_metrics", {}) if not f.startswith("segment_metrics.")
                            else data,
                            f, np.nan
                        )
                    rows.append(row)
                except Exception as e:
                    print("[WARN] cannot parse", p, ":", e)
    return pd.DataFrame(rows)

def _preprocess_for_clustering(df: pd.DataFrame, used_cols: list[str]) -> np.ndarray:
    X = df[used_cols].copy()

    # логирование для указанных столбцов (только если значение >= 0 и столбец не sign-sensitive)
    for c in LOG1P_COLS:
        if c in X.columns and c not in SIGN_SENSITIVE:
            X[c] = X[c].apply(lambda v: np.log1p(v) if (pd.notnull(v) and v >= 0) else v)

    # простая иммутация NaN медианой столбца
    for c in X.columns:
        med = np.nanmedian(X[c].values)
        X[c] = X[c].fillna(med)

    # робаст-скейлинг + L2-нормализация
    scaler = RobustScaler(quantile_range=(10, 90))
    Xs = scaler.fit_transform(X.values)
    Xn = normalize(Xs, norm="l2", axis=1)
    return Xn

# --------------------------
# main
# --------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = _load_all_reports(RESULTS_DIR, FEATURES)
    if df.empty:
        print(f"[ERROR] No rhythmicity_report.json found under {RESULTS_DIR.resolve()}")
        return

    used_cols = [c for c in FEATURES if c in df.columns]
    if not used_cols:
        print("[ERROR] No requested FEATURES present in data")
        return

    # подготовка данных для обучения (нормализованные — только для модели)
    Xn = _preprocess_for_clustering(df, used_cols)

    # KMeans на 5 кластеров
    km = KMeans(n_clusters=K, random_state=SEED, n_init="auto")
    labels = km.fit_predict(Xn)

    # формируем CSV: все исходные метрики (как в файле, без скейлинга) + класс
    out_df = df[["video_id"] + used_cols].copy()
    out_df["class"] = labels  # 0..4

    out_path = OUT_DIR / "cluster_assignments_5k.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print("Saved:", out_path.resolve())

if __name__ == "__main__":
    main()
