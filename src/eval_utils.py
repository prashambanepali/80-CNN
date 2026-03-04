import json
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score
from .config import CLASS_NAMES

def compute_metrics(y_true_idx, y_prob):
    y_pred_idx = np.argmax(y_prob, axis=1)

    acc = float(accuracy_score(y_true_idx, y_pred_idx))
    f1m = float(f1_score(y_true_idx, y_pred_idx, average="macro"))

    cm = confusion_matrix(y_true_idx, y_pred_idx)

    y_true_1hot = np.eye(len(CLASS_NAMES))[y_true_idx]
    try:
        auc_ovr_macro = float(roc_auc_score(y_true_1hot, y_prob, multi_class="ovr", average="macro"))
        auc_ovr_micro = float(roc_auc_score(y_true_1hot, y_prob, multi_class="ovr", average="micro"))
    except Exception:
        auc_ovr_macro = None
        auc_ovr_micro = None

    report = classification_report(y_true_idx, y_pred_idx, target_names=CLASS_NAMES, digits=4)

    return {
        "accuracy": acc,
        "f1_macro": f1m,
        "auc_ovr_macro": auc_ovr_macro,
        "auc_ovr_micro": auc_ovr_micro,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred_idx": y_pred_idx,
    }

def save_metrics(out_dir: Path, metrics: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "classification_report.txt").write_text(metrics["classification_report"], encoding="utf-8")

    j = {
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "auc_ovr_macro": metrics["auc_ovr_macro"],
        "auc_ovr_micro": metrics["auc_ovr_micro"],
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }
    (out_dir / "metrics.json").write_text(json.dumps(j, indent=2), encoding="utf-8")
