from __future__ import annotations
from typing import Dict, List, Union, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, normalize

# --- какие поля выдёргиваем из отчёта (точечная нотация поддерживается)
FEATURES = [
    "cadence_hz",
    "period_cv",
    "rhythmicity_index",
    "smoothness_index",
    "pauses.total_pause_s",
    "pauses.pause_ratio",
    "mean_amp_deg",
    "amp_trend_slope_deg_per_min",
    "amp_drop_frac_1to3",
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

# --- лог-преобразование (log1p) — только для неотрицательных, и не для sign-sensitive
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

def _get_nested(d: Dict, dotted: str, default=np.nan):
    """Достаёт значение из вложенного словаря по ключу в точечной нотации; 
    при отсутствии любого узла по пути возвращает default.
    
        Args:
            - d - Dict - исходный вложенный словарь с данными
            - dotted - str - ключ вида 'a.b.c', где части разделены точкой
            - default - Any - значение по умолчанию, которое вернуть, если путь не найден (по умолчанию: numpy.nan)

        Returns:
            - value - Any - найденное значение по указанному пути либо default, если хотя бы один уровень отсутствует

        Exception:
            - TypeError - когда dotted не строка (нельзя вызвать .split) или d не является словарём верхнего уровня
        """
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def extract_features_from_report(report: Dict, feature_list: List[str] = FEATURES) -> Dict[str, float]:
    """Извлекает указанные признаки из отчёта анализатора: берёт метрики из 'global_metrics' и, 
    при необходимости, верхнеуровневые поля (segment_metrics., pauses.); возвращает плоский словарь признаков.
    
        Args:
            - report - Dict - словарь отчёта (как rhythmicity_report.json), 
        содержащий 'global_metrics' и/или поля сегментов/пауз
            - feature_list - List[str] - список имён признаков (точечная нотация поддерживается), которые нужно извлечь

        Returns:
            - features - Dict[str, float] - словарь {имя_признака: значение}, 
        где отсутствующие значения заполняются numpy.nan

        Exception:
            - TypeError - когда report не является словарём или feature_list содержит нестроковые элементы
    """
    # большинство метрик лежат в global_metrics, сегменты — на верхнем уровне
    gm = report.get("global_metrics", {}) if isinstance(report.get("global_metrics"), dict) else {}
    row: Dict[str, float] = {}
    for f in feature_list:
        src = gm if not f.startswith("segment_metrics.") and not f.startswith("pauses.") else report
        row[f] = _get_nested(src, f, np.nan)
    return row

def build_features_dataframe(
    reports: Union[Dict, List[Dict]],
    feature_list: List[str] = FEATURES
) -> pd.DataFrame:
    """Формирует таблицу признаков из одного или нескольких отчётов: извлекает заданные признаки и 
    возвращает DataFrame только с нужными колонками.
        
        Args:
            - reports - Dict | List[Dict] - один отчёт или список отчётов анализатора
            - feature_list - List[str] - список имён признаков, которые оставить в итоговой таблице

        Returns:
            - df - pandas.DataFrame - таблица, где строки соответствуют отчётам, 
            а колонки — признакам из feature_list (в порядке списка)

        Exception:
            - TypeError - когда reports не словарь и не список словарей, либо feature_list не является списком строк
    """
    if isinstance(reports, dict):
        rows = [extract_features_from_report(reports, feature_list)]
    else:
        rows = [extract_features_from_report(r, feature_list) for r in reports]
    df = pd.DataFrame(rows)
    
    cols = [c for c in feature_list if c in df.columns]
    return df[cols]