import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf

from src.config import ELA_DIR, SRM_DIR, MODELS_DIR, LOGS_DIR, CLASS_NAMES, IMG_SIZE, SEED
from src.dataset import list_feature_pairs, split_items, make_tf_dataset
from src.model import build_two_branch_cnn

def _setup_gpu():
    # Prevent TF from grabbing all VRAM at once
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print("GPU memory growth setup warning:", e)

def main():
    _setup_gpu()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    items = list_feature_pairs(ELA_DIR, SRM_DIR)
    train_items, val_items, test_items = split_items(items, seed=SEED)

    print(f"Total: {len(items)}")
    print(f"Train: {len(train_items)} | Val: {len(val_items)} | Test: {len(test_items)}")

    # Try 32 if your GPU memory allows; if you get OOM, return to 16.
    batch_size = 16

    train_ds = make_tf_dataset(train_items, batch_size=batch_size, training=True)
    val_ds   = make_tf_dataset(val_items,   batch_size=batch_size, training=False)

    # Slightly bigger model than before
    model = build_two_branch_cnn(
        img_size=IMG_SIZE,
        num_classes=len(CLASS_NAMES),
        dropout=0.40,
        base_filters=48
    )

    # ✅ Better optimizer for generalization
    optimizer = tf.keras.optimizers.Adam(learning_rate=3e-4)

    # ✅ Helps macro-F1 and reduces overconfidence
    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=["accuracy"]
    )

    ckpt_path = str(MODELS_DIR / "best_custom_cnn1.keras")

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", mode="max", patience=10, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir=str(LOGS_DIR))
    ]

    model.summary()

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=50,
        callbacks=callbacks
    )

    model.save(MODELS_DIR / "last_custom_cnn1.keras")
    print("Training finished.")

if __name__ == "__main__":
    main()