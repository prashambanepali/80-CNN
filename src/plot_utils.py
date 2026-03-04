import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, auc
from .config import CLASS_NAMES

def plot_confusion_matrix(cm: np.ndarray, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(tick_marks, CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_roc_auc(y_true_idx: np.ndarray, y_prob: np.ndarray, out_path: Path):
    n = len(CLASS_NAMES)
    y_true = np.eye(n)[y_true_idx]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure()

    # micro-average
    fpr_micro, tpr_micro, _ = roc_curve(y_true.ravel(), y_prob.ravel())
    roc_micro = auc(fpr_micro, tpr_micro)
    plt.plot(fpr_micro, tpr_micro, label=f"micro (AUC={roc_micro:.4f})")

    # per class
    for i, cname in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        roc_i = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{cname} (AUC={roc_i:.4f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curves (OvR)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
