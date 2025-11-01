import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix, 
                            ConfusionMatrixDisplay, classification_report)
import xgboost as xgb

import matplotlib.pyplot as plt

from pathlib import Path
import json

PATH_2_DATASET: Path = Path("../../cluster_results/cluster_assignments.csv")
PATH_2_MODEL: Path = Path("./XGBoost.json")
PATH_2_COLUMNS: Path = Path("./train_columns.json")

# ===== обучение (5 классов) =====
def study_XGBoost(x: pd.DataFrame, y: pd.Series) -> None:
    num_classes = int(pd.Series(y).nunique())
    assert num_classes == 5, f"ожидалось 5 классов, найдено {num_classes}"

    params = {
        "objective": "multi:softprob",
        "num_class": num_classes,
        "eta": 0.05,
        "max_depth": 6,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "tree_method": "hist",
        "eval_metric": "mlogloss",
        "seed": 42,
        "nthread": -1,
    }

    num_boost_round = 2000
    early_stopping_rounds = 50

    k = 5
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)

    fold_metrics, best_its = [], []

    for fold, (tr_idx, val_idx) in enumerate(skf.split(x, y), start=1):
        X_tr, X_val = x.iloc[tr_idx], x.iloc[val_idx]
        y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        dtrain = xgb.DMatrix(X_tr, label=y_tr)
        dvalid = xgb.DMatrix(X_val, label=y_val)

        bst = xgb.train(
            params=params,
            dtrain=dtrain,
            num_boost_round=num_boost_round,
            evals=[(dtrain, "train"), (dvalid, "valid")],
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=False,
        )

        proba = bst.predict(dvalid, iteration_range=(0, bst.best_iteration + 1))  # (n, C)
        y_pred = np.argmax(proba, axis=1)

        acc = accuracy_score(y_val, y_pred)
        f1m = f1_score(y_val, y_pred, average="macro")
        fold_metrics.append((acc, f1m))
        best_its.append(bst.best_iteration + 1)

        print(f"[Fold {fold}] Acc={acc:.4f} | F1-macro={f1m:.4f} | best_trees={best_its[-1]}")

    acc_mean = np.mean([m[0] for m in fold_metrics])
    acc_std  = np.std([m[0] for m in fold_metrics])
    f1m_mean = np.mean([m[1] for m in fold_metrics])
    f1m_std  = np.std([m[1] for m in fold_metrics])
    best_trees = int(np.median(best_its))

    print(f"\nCV {k}-fold: Acc={acc_mean:.4f}±{acc_std:.4f} | F1-macro={f1m_mean:.4f}±{f1m_std:.4f}")
    print(f"Chosen n_estimators (median of best): {best_trees}")

    # финальное обучение на всём датасете
    dfull = xgb.DMatrix(x, label=y)
    bst_final = xgb.train(
        params=params,
        dtrain=dfull,
        num_boost_round=best_trees,
        evals=[(dfull, "train")],
        verbose_eval=False,
    )

    # сохраняем модель и порядок колонок
    bst_final.save_model(str(PATH_2_MODEL))
    PATH_2_COLUMNS.write_text(json.dumps(list(x.columns), ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved model to: {PATH_2_MODEL}")
    print(f"Saved columns to: {PATH_2_COLUMNS}")

    # (опц.) сохранить предсказания на всём наборе
    # p_all = bst_final.predict(dfull)                  # (n, 5)
    # y_pred_all = np.argmax(p_all, axis=1)
    # proba_df = pd.DataFrame(p_all, columns=[f"p_class_{c}" for c in range(num_classes)])

    # out = pd.concat(
    #     [x.reset_index(drop=True),
    #      pd.Series(y_pred_all, name="pred_class"),
    #      proba_df.reset_index(drop=True)],
    #     axis=1
    # )

    # out.to_csv("xgb_predictions.csv", index=False)
    # print("Saved: xgb_predictions.csv")


# ===== валидация / тест =====
def validation_XGBoost(x: pd.DataFrame, y: pd.Series) -> None:
    # приводим колонки к обучающему порядку
    if not PATH_2_COLUMNS.exists():
        raise FileNotFoundError(f"Нет файла с колонками: {PATH_2_COLUMNS}")
    cols = json.loads(PATH_2_COLUMNS.read_text(encoding="utf-8"))
    missing = [c for c in cols if c not in x.columns]
    if missing:
        raise ValueError(f"В тестовых данных нет колонок из тренинга: {missing}")
    x = x[cols]

    # грузим модель
    if not PATH_2_MODEL.exists():
        raise FileNotFoundError(f"Не найдена модель: {PATH_2_MODEL}")
    bst = xgb.Booster()
    bst.load_model(str(PATH_2_MODEL))

    # предсказания
    dtest = xgb.DMatrix(x)
    proba = bst.predict(dtest)          # (n, 5)
    y_pred = np.argmax(proba, axis=1)

    # метрики
    acc = accuracy_score(y, y_pred)
    f1m = f1_score(y, y_pred, average="macro")
    print(f"\nTEST => Accuracy: {acc:.4f} | F1-macro: {f1m:.4f}\n")
    print("Classification report:")
    print(classification_report(y, y_pred, digits=4))

    # матрицы ошибок
    labels = np.unique(y)
    cm      = confusion_matrix(y, y_pred, labels=labels)
    cm_norm = confusion_matrix(y, y_pred, labels=labels, normalize="true")

    fig, ax = plt.subplots(1, 2, figsize=(11,5))

    ConfusionMatrixDisplay(cm, display_labels=labels).plot(values_format="d", cmap="Blues", ax=ax[0], colorbar=False)
    ax[0].set_title("Confusion Matrix (raw)")

    ConfusionMatrixDisplay(cm_norm, display_labels=labels).plot(values_format=".2f", cmap="Blues", ax=ax[1], colorbar=False)
    ax[1].set_title("Confusion Matrix (normalized by true)")

    plt.tight_layout()
    plt.show()


# ===== пример использования =====
def main():
    df = pd.read_csv(PATH_2_DATASET)
    df = df.drop(columns=["video_id"], errors="ignore")

    X = df.drop(columns=["class"])
    y = df["class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print("train class counts:\n", y_train.value_counts())
    print("test  class counts:\n",  y_test.value_counts())

    study_XGBoost(X_train, y_train)
    validation_XGBoost(X_test, y_test)

if __name__ == "__main__":
    main()