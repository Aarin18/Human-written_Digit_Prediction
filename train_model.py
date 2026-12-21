"""Download MNIST, train a scikit-learn MLPClassifier with light augmentation, and save with joblib."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time

import joblib
import numpy as np
from scipy import ndimage
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neural_network import MLPClassifier

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "mnist_mlp_model.joblib"
DATA_DIR = Path(__file__).parent / "data"


def augment_digit(img_flat: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply subtle affine/stroke perturbations so the model handles drawn & photo inputs."""
    img = img_flat.reshape(28, 28)

    angle_deg = rng.uniform(-12.0, 12.0)
    scale = rng.uniform(0.88, 1.12)
    shift_y = rng.uniform(-2.0, 2.0)
    shift_x = rng.uniform(-2.0, 2.0)

    theta = np.deg2rad(angle_deg)
    cos_t = np.cos(theta) / scale
    sin_t = np.sin(theta) / scale
    rot_matrix = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)

    center = np.array([13.5, 13.5], dtype=np.float32)
    offset = center - rot_matrix @ center - np.array([shift_y, shift_x], dtype=np.float32)

    aug = ndimage.affine_transform(
        img,
        matrix=rot_matrix,
        offset=offset,
        order=1,
        mode="constant",
        cval=0.0,
    )

    # Occasionally slightly thicken strokes to mirror marker/canvas brush strokes.
    roll = rng.random()
    if roll < 0.22:
        aug = ndimage.grey_dilation(aug, size=(2, 2))
    elif roll < 0.35:
        aug = ndimage.gaussian_filter(aug, sigma=0.6)
        max_v = float(aug.max())
        if max_v > 0:
            aug = aug / max_v

    return np.clip(aug, 0.0, 1.0).astype(np.float32).ravel()


def main() -> None:
    t0 = time.perf_counter()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading / loading MNIST dataset (mnist_784)...")
    mnist = fetch_openml(
        "mnist_784",
        version=1,
        as_frame=False,
        parser="auto",
        data_home=str(DATA_DIR),
    )

    X = (mnist.data / 255.0).astype(np.float32)
    y = mnist.target.astype(np.int64)

    # Official MNIST split: first 60,000 train, last 10,000 test.
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    print(f"Loaded MNIST in {time.perf_counter() - t0:.1f}s: train={X_train.shape}, test={X_test.shape}")

    print("Generating augmented training samples for drawn/uploaded robustness...")
    t_aug = time.perf_counter()
    rng = np.random.default_rng(42)
    X_aug = np.empty_like(X_train)
    for i in range(len(X_train)):
        X_aug[i] = augment_digit(X_train[i], rng)
    print(f"Augmentation complete in {time.perf_counter() - t_aug:.1f}s")

    X_train_full = np.vstack([X_train, X_aug])
    y_train_full = np.concatenate([y_train, y_train])

    print("Training MLPClassifier (256, 128) on 120,000 samples...")
    t_train = time.perf_counter()
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=35,
        early_stopping=True,
        n_iter_no_change=5,
        validation_fraction=0.1,
        random_state=42,
        verbose=True,
    )
    model.fit(X_train_full, y_train_full)
    print(f"Training finished in {time.perf_counter() - t_train:.1f}s (epochs: {model.n_iter_})")

    # Evaluate on unseen official MNIST test set (0-9).
    y_pred_0_9 = model.predict(X_test)
    acc_0_9 = float(accuracy_score(y_test, y_pred_0_9))

    # Evaluate 1-9 restricted accuracy on test digits 1-9.
    mask_1_9 = y_test >= 1
    probs_1_9 = model.predict_proba(X_test[mask_1_9])
    classes = np.array([int(c) for c in model.classes_])
    keep_cols = classes >= 1
    pred_1_9 = classes[keep_cols][np.argmax(probs_1_9[:, keep_cols], axis=1)]
    acc_1_9 = float(accuracy_score(y_test[mask_1_9], pred_1_9))

    per_class_acc = {}
    for digit in range(10):
        idx = y_test == digit
        per_class_acc[digit] = float(accuracy_score(y_test[idx], y_pred_0_9[idx]))

    print(f"\nTest accuracy (0-9): {acc_0_9 * 100:.2f}%")
    print(f"Test accuracy (1-9): {acc_1_9 * 100:.2f}%")
    print("\nClassification report (0-9):")
    print(classification_report(y_test, y_pred_0_9, digits=4))

    bundle = {
        "model": model,
        "accuracy_0_9": acc_0_9,
        "accuracy_1_9": acc_1_9,
        "per_class_accuracy": per_class_acc,
        "classes": [int(c) for c in model.classes_],
        "train_samples": int(len(X_train_full)),
        "test_samples": int(len(X_test)),
        "epochs": int(model.n_iter_),
        "dataset": "MNIST (mnist_784)",
        "model_name": "MLPClassifier (256, 128)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    joblib.dump(bundle, MODEL_PATH, compress=3)
    size_mb = MODEL_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved joblib model bundle to {MODEL_PATH} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
