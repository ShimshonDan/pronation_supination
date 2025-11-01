import pronation_supination_analysis as preprocessing
from pronation_supination_analysis import set_path

from XGBoost import (get_class, 
                     build_features_dataframe, 
                     get_grades, get_param_table)

import json
from pathlib import Path

set_path("data/", ".")
preprocessing.get_features()

path = Path(r"ps_results/pipeline_summary.jsonl")
with path.open("r", encoding="utf-8") as f:
    pipline_summary = json.load(f)

path = Path(pipline_summary['outputs']['report_json'])

with path.open("r", encoding="utf-8") as f:
    report = json.load(f)

df = build_features_dataframe(report)
y_pred, proba = get_class(df)
print("\n=== Grade by video ===")
print(f"Grage: {get_grades(y_pred)[0]}")

print("\n=== Report by video ===")
res = get_param_table(
    class_=y_pred,
    df_input=df,
)
print(res)