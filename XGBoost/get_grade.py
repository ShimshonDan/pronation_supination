import xgboost as xgb
import numpy as np
import pandas as pd

from pathlib import Path
import json
from typing import Optional, Sequence, Union, List

BASE_DIR     = Path(__file__).resolve().parent
PATH_2_MODEL   = BASE_DIR / "model/XGBoost.json"
PATH_2_COLUMNS = BASE_DIR / "model/train_columns.json" 
PATH_2_MAPPING = BASE_DIR / "model/cluster_to_level.json"
PATH_2_TABLE = BASE_DIR / "model/cluster_grading_table.csv"

def get_class(x: pd.DataFrame) -> list[int]:
    """Загружает обученные артефакты (список колонок и XGBoost-модель), 
    проверяет соответствие входных данных обучающим колонкам, 
    выполняет инференс и возвращает предсказанные классы и вероятности.

        Args:
            - x - pandas.DataFrame - таблица признаков (по строке на наблюдение); 
        обязана содержать те же колонки и в том же порядке, что в train_columns.json

        Returns:
            - (y_pred, proba) - Tuple[numpy.ndarray, numpy.ndarray] - кортеж из:
                y_pred — вектор предсказанных меток кластеров (int) длины n_samples,
                proba — матрица вероятностей размера (n_samples, n_classes)

        Exception:
            - FileNotFoundError - когда отсутствует файл с колонками (train_columns.json) или файл модели (XGBoost.json)
            - ValueError - когда во входной таблице отсутствуют обучающие колонки или есть лишние по сравнению 
        с train_columns.json
    """
    if PATH_2_COLUMNS.exists():
        cols = json.loads(PATH_2_COLUMNS.read_text(encoding="utf-8"))
        missing = [c for c in cols if c not in x.columns]
        extra   = [c for c in x.columns if c not in cols]
    
        if missing:
            raise ValueError(f"В тестовых данных отсутствуют обучающие колонки: {missing}")
        x = x[cols]
    
    else:
        raise FileNotFoundError(f"Не найден {PATH_2_COLUMNS}. Сохраните список колонок при обучении.")

    if not PATH_2_MODEL.exists():
        raise FileNotFoundError(f"Модель не найдена: {PATH_2_MODEL}")
    
    bst = xgb.Booster()
    bst.load_model(str(PATH_2_MODEL))

    # 3) Предикт
    dtest = xgb.DMatrix(x)
    pred = bst.predict(dtest)

    y_pred = np.argmax(pred, axis=1)
    proba  = pred

    return y_pred, proba
 
def _first_existing(df: pd.DataFrame, cols: Sequence[str]) -> Optional[pd.Series]:
    """Возвращает первую существующую колонку из заданного списка имен, 
    приведённую к числовому типу (нечисловые значения превращаются в NaN).
    
        Args:
            - df - pandas.DataFrame - таблица признаков
            - cols - Sequence[str] - упорядоченный список альтернативных имён колонок-кандидатов

        Returns:
            - series - Optional[pandas.Series] - найденная колонка, 
            приведённая к числовому типу (или None, если ни одна из колонок не обнаружена)
    """
    for c in cols:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce")
    return None

def _compute_period_cv_series(df: pd.DataFrame) -> Optional[pd.Series]:
    """Строит числовой ряд коэффициента вариации периода: берёт колонку 'period_cv', 
    если есть; иначе вычисляет как 1 − rhythmicity_index.

        Args:
            - df - pandas.DataFrame - таблица признаков с возможными колонками 'period_cv' и/или 'rhythmicity_index'
            
        Returns:
            - series - Optional[pandas.Series] - ряд значений period_cv (float) 
            - None, если обе колонки отсутствуют
    """
    
    if "period_cv" in df.columns:
        return pd.to_numeric(df["period_cv"], errors="coerce")
    if "rhythmicity_index" in df.columns:
        ri = pd.to_numeric(df["rhythmicity_index"], errors="coerce")
        return 1.0 - ri
    return None

def get_grades(class_: Union[int, Sequence[int], np.ndarray, pd.Series],
                as_frame: bool = True, strict: bool = True,):
    
    if not PATH_2_MAPPING.exists():
        raise FileNotFoundError(f"Не найден mapping JSON: {PATH_2_MAPPING}")

    mapping_raw = json.loads(PATH_2_MAPPING.read_text(encoding="utf-8"))
    mapping = {int(k): int(v) for k, v in mapping_raw.items()}

    classes = np.asarray(class_).astype(int).ravel()

    levels = np.array([mapping.get(int(c), np.nan) for c in classes], dtype=float)

    if strict:
        missing_mask = np.isnan(levels)
        if missing_mask.any():
            missing_classes = np.unique(classes[missing_mask]).tolist()
            raise KeyError(f"В маппинге нет классов: {missing_classes}")
        return levels.astype(int, copy=False)

    return levels

def get_param_table(class_: Union[Sequence[int], np.ndarray, pd.Series],
                    df_input: pd.DataFrame) -> Union[pd.DataFrame, List[pd.DataFrame]]:
    """Преобразует предсказанные классы модели в уровни тяжести (grade) по JSON-маппингу «класс → уровень».
    
    Args:
        - class_ - int | Sequence[int] | numpy.ndarray | pandas.Series - предсказанные класс(ы) модели
        - as_frame - bool - (зарезервировано) игнорируется в текущей реализации
        - strict - bool - если True, отсутствие класса в маппинге приводит к исключению; 
        если False, отсутствующие значения помечаются NaN

    Returns:
        - levels - numpy.ndarray - массив уровней тяжести; 
            при strict=True — целочисленный массив (int), 
            при strict=False — вещественный массив (float) с возможными NaN

    Exception:
        - FileNotFoundError - когда отсутствует JSON-маппинг (cluster_to_level.json)
        - KeyError - когда strict=True и в маппинге нет некоторых классов из входа
    """
    
    cls = pd.Series(class_, name="class").astype(int)
    if len(cls) != len(df_input):
        raise ValueError(f"Длины class_ ({len(cls)}) и df_input ({len(df_input)}) не совпадают.")

    mapping_raw = json.loads(PATH_2_MAPPING.read_text(encoding="utf-8"))
    mapping = {int(k): int(v) for k, v in mapping_raw.items()}
    tbl = pd.read_csv(PATH_2_TABLE)

    keep = {
        "cluster","level_0_4","severity_score","n_items",
        "median_amp_deg","median_cadence_hz","median_period_cv",
        "median_pause_ratio","median_smoothness","median_amp_drop_frac","median_latency_t_pct"
    }
    tbl = tbl[[c for c in tbl.columns if c in keep]].rename(columns={
        "cluster":"class",
        "level_0_4":"level",
        "median_amp_deg":"map__amp_deg",
        "median_cadence_hz":"map__cadence_hz",
        "median_period_cv":"map__period_cv",
        "median_pause_ratio":"map__pause_ratio",
        "median_smoothness":"map__smoothness",
        "median_amp_drop_frac":"map__amp_drop",
    })
    tbl["class"] = tbl["class"].astype(int)
    tbl["level"] = tbl["level"].astype(int)

    s_amp    = _first_existing(df_input, ["mean_amp_deg"])
    s_cad    = _first_existing(df_input, ["cadence_hz"])
    s_cv     = _compute_period_cv_series(df_input)
    s_smooth = _first_existing(df_input, ["smoothness_index"])
    s_drop   = _first_existing(df_input, ["amp_drop_frac_1to3"])

    order = [
        ("amp_deg",    s_amp,    "map__amp_deg"),
        ("cadence_hz", s_cad,    "map__cadence_hz"),
        ("period_cv",  s_cv,     "map__period_cv"),
        ("smoothness", s_smooth, "map__smoothness"),
        ("amp_drop",   s_drop,   "map__amp_drop"),
    ]

    results: List[pd.DataFrame] = []

    for idx, c in enumerate(cls):
        level = mapping.get(int(c), None)
        row_tbl = tbl[(tbl["class"] == int(c)) & (tbl["level"] == int(level))]
        map_vals = row_tbl.iloc[0] if not row_tbl.empty else pd.Series(dtype=float)

        rows = []
        for name, s_in, map_col in order:
            input_val = None if s_in is None else s_in.iloc[idx]
            map_val   = map_vals.get(map_col, np.nan)
            rows.append({
                "Parameter": name,
                "Patient value": None if pd.isna(input_val) else float(input_val),
                "Threshold value": None if pd.isna(map_val) else float(map_val),
            })

        one_df = pd.DataFrame(rows)
        results.append(one_df)

    return results[0] if len(results) == 1 else results