import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    cohen_kappa_score,
    roc_auc_score,
    roc_curve,
    auc
)

from src.config import ELA_DIR, SRM_DIR, MODELS_DIR, EVAL_DIR, CLASS_NAMES, SEED
from src.dataset import list_feature_pairs, split_items, make_tf_dataset


def plot_confusion_matrix_counts(cm: np.ndarray, labels, out_path: Path, title="Confusion Matrix (Counts)"):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    # write numbers
    thresh = cm.max() * 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(int(cm[i, j])),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=10
            )

    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrix_normalized(cm: np.ndarray, labels, out_path: Path, title="Confusion Matrix (Normalized %)"):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, cm_sum, out=np.zeros_like(cm, dtype=float), where=(cm_sum != 0))  # 0..1
    cm_pct = cm_norm * 100.0

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm_pct, interpolation="nearest")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)

    thresh = cm_pct.max() * 0.5
    for i in range(cm_pct.shape[0]):
        for j in range(cm_pct.shape[1]):
            ax.text(
                j, i, f"{cm_pct[i, j]:.1f}%",
                ha="center", va="center",
                color="white" if cm_pct[i, j] > thresh else "black",
                fontsize=10
            )

    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_roc_auc(y_true_idx: np.ndarray, y_prob: np.ndarray, labels, out_path: Path):
    """
    ROC curves One-vs-Rest for each class + micro-average
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(labels)
    y_true_1hot = np.eye(n)[y_true_idx]  # (N,n)

    fig, ax = plt.subplots(figsize=(10, 8))

    # micro-average
    fpr_micro, tpr_micro, _ = roc_curve(y_true_1hot.ravel(), y_prob.ravel())
    auc_micro = auc(fpr_micro, tpr_micro)
    ax.plot(fpr_micro, tpr_micro, label=f"micro (AUC={auc_micro:.4f})")

    # per class
    for i, name in enumerate(labels):
        fpr, tpr, _ = roc_curve(y_true_1hot[:, i], y_prob[:, i])
        auc_i = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc_i:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_title("ROC Curves (OvR)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    # Build test split (same seed => consistent split)
    items = list_feature_pairs(ELA_DIR, SRM_DIR)
    _, _, test_items = split_items(items, seed=SEED)

    test_ds = make_tf_dataset(test_items, batch_size=32, training=False)

    model_path = MODELS_DIR / "best_custom_cnn1.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Best model not found: {model_path}")

    model = tf.keras.models.load_model(model_path)

    # Collect predictions
    y_true_idx = []
    y_prob = []

    for (x_ela, x_srm), y in test_ds:
        prob = model.predict([x_ela, x_srm], verbose=0)  # (B,5)
        y_prob.append(prob)
        y_true_idx.append(np.argmax(y.numpy(), axis=1))

    y_prob = np.concatenate(y_prob, axis=0)
    y_true_idx = np.concatenate(y_true_idx, axis=0)
    y_pred_idx = np.argmax(y_prob, axis=1)

    # ---- Metrics ----
    acc = float(accuracy_score(y_true_idx, y_pred_idx))
    f1_macro = float(f1_score(y_true_idx, y_pred_idx, average="macro"))
    f1_weighted = float(f1_score(y_true_idx, y_pred_idx, average="weighted"))
    prec_macro = float(precision_score(y_true_idx, y_pred_idx, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_idx, y_pred_idx, average="macro", zero_division=0))
    kappa = float(cohen_kappa_score(y_true_idx, y_pred_idx))

    # ROC-AUC (OvR)
    y_true_1hot = np.eye(len(CLASS_NAMES))[y_true_idx]
    try:
        auc_macro_ovr = float(roc_auc_score(y_true_1hot, y_prob, multi_class="ovr", average="macro"))
        auc_micro_ovr = float(roc_auc_score(y_true_1hot, y_prob, multi_class="ovr", average="micro"))
    except Exception:
        auc_macro_ovr = None
        auc_micro_ovr = None

    report_txt = classification_report(
        y_true_idx, y_pred_idx, target_names=CLASS_NAMES, digits=4, zero_division=0
    )

    # Per-class F1 extracted cleanly
    per_class_f1 = f1_score(y_true_idx, y_pred_idx, average=None)
    per_class_precision = precision_score(y_true_idx, y_pred_idx, average=None, zero_division=0)
    per_class_recall = recall_score(y_true_idx, y_pred_idx, average=None, zero_division=0)

    # ---- Print summary ----
    print("\n==== TEST METRICS ====")
    print(f"Accuracy        : {acc:.4f}")
    print(f"Macro Precision : {prec_macro:.4f}")
    print(f"Macro Recall    : {rec_macro:.4f}")
    print(f"Macro F1        : {f1_macro:.4f}")
    print(f"Weighted F1     : {f1_weighted:.4f}")
    print(f"Cohen Kappa     : {kappa:.4f}")
    print(f"AUC macro OvR   : {auc_macro_ovr}")
    print(f"AUC micro OvR   : {auc_micro_ovr}")

    print("\n==== PER-CLASS (Precision / Recall / F1) ====")
    for i, name in enumerate(CLASS_NAMES):
        print(f"{name:18s}  P={per_class_precision[i]:.4f}  R={per_class_recall[i]:.4f}  F1={per_class_f1[i]:.4f}")

    print("\n==== CLASSIFICATION REPORT ====\n")
    print(report_txt)

    # ---- Save files ----
    (EVAL_DIR / "classification_report1.txt").write_text(report_txt, encoding="utf-8")

    metrics_json = {
        "accuracy": acc,
        "macro_precision": prec_macro,
        "macro_recall": rec_macro,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
        "cohen_kappa": kappa,
        "auc_macro_ovr": auc_macro_ovr,
        "auc_micro_ovr": auc_micro_ovr,
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(per_class_precision[i]),
                "recall": float(per_class_recall[i]),
                "f1": float(per_class_f1[i]),
            }
            for i in range(len(CLASS_NAMES))
        },
    }
    (EVAL_DIR / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")

    # ---- Confusion matrices ----
    cm = confusion_matrix(y_true_idx, y_pred_idx)
    plot_confusion_matrix_counts(cm, CLASS_NAMES, EVAL_DIR / "confusion_matrix.png")
    plot_confusion_matrix_normalized(cm, CLASS_NAMES, EVAL_DIR / "confusion_matrix_norm.png")

    # ---- ROC curve plot ----
    plot_roc_auc(y_true_idx, y_prob, CLASS_NAMES, EVAL_DIR / "roc_auc.png")

    print("\nSaved outputs to:", str(EVAL_DIR))


if __name__ == "__main__":
    main()