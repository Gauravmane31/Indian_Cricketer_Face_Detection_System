import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.config import (
    BATCH_SIZE,
    CLASS_NAMES,
    EPOCHS,
    LEARNING_RATE,
    MIN_IMAGES_PER_CLASS,
    MODELS_DIR,
    MODEL_PATH,
    MODEL_SELECTION_PATH,
    METADATA_DIR,
    RANDOM_SEED,
    SPLITS_DIR,
)
from src.dataset_loader import class_mapping, load_image_arrays
from src.embedding_svm import train_embedding_svm
from src.model import build_model
from src.utils import set_random_seed


def train(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    fine_tune: bool = False,
) -> dict:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow is unavailable; training cannot start.") from exc

    counts = {
        split: {
            class_name: len(
                [
                    path
                    for path in (SPLITS_DIR / split / class_name).glob("*")
                    if path.is_file()
                    and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                ]
            )
            for class_name in CLASS_NAMES
        }
        for split in ("train", "validation")
    }
    insufficient = {
        label: count
        for label, count in counts["train"].items()
        if count < MIN_IMAGES_PER_CLASS
    }
    if insufficient:
        raise ValueError(
            "Insufficient training images per class. "
            f"Need at least {MIN_IMAGES_PER_CLASS}; actual counts: {insufficient}"
        )
    if any(count == 0 for count in counts["validation"].values()):
        raise ValueError(f"Every class needs validation images: {counts['validation']}")

    set_random_seed(RANDOM_SEED)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        SPLITS_DIR / "train",
        class_names=list(CLASS_NAMES),
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode="int",
        seed=RANDOM_SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        SPLITS_DIR / "validation",
        class_names=list(CLASS_NAMES),
        image_size=(224, 224),
        batch_size=batch_size,
        label_mode="int",
        shuffle=False,
    )
    options = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(options)
    val_ds = val_ds.prefetch(options)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model = build_model()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            str(MODEL_PATH), monitor="val_loss", save_best_only=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6
        ),
    ]
    devices = tf.config.list_physical_devices("GPU")
    started = time.monotonic()
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks
    )
    fine_tuning_epochs = 0
    if fine_tune:
        base = next(
            layer
            for layer in model.layers
            if isinstance(layer, tf.keras.Model)
            and layer.name.startswith("mobilenetv2")
        )
        base.trainable = True
        for layer in base.layers[:-20]:
            layer.trainable = False
        for layer in base.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        fine_history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=max(1, epochs // 2),
            callbacks=callbacks,
        )
        fine_tuning_epochs = len(fine_history.history.get("loss", []))
        history.history = {
            key: history.history.get(key, []) + fine_history.history.get(key, [])
            for key in set(history.history) | set(fine_history.history)
        }
    duration = time.monotonic() - started
    x_validation, y_validation = load_image_arrays("validation")
    mobile_probabilities = model.predict(x_validation, verbose=0)
    mobile_predictions = np.argmax(mobile_probabilities, axis=1)
    mobile_validation = {
        "validation_accuracy": float(accuracy_score(y_validation, mobile_predictions)),
        "validation_macro_f1": float(
            f1_score(y_validation, mobile_predictions, average="macro", zero_division=0)
        ),
        "validation_images": int(len(y_validation)),
    }

    try:
        svm_results = train_embedding_svm()
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        svm_results = {"status": "unavailable", "reason": str(exc)}
    comparison = {
        "mobilenetv2": {
            "status": "trained",
            "model": "ImageNet MobileNetV2 transfer learning",
            **mobile_validation,
            "model_path": str(MODEL_PATH),
        },
        "facenet_svm": svm_results,
    }
    candidates = {
        name: values
        for name, values in comparison.items()
        if values.get("status") == "trained"
    }
    selected_backend = max(
        candidates,
        key=lambda name: (
            candidates[name]["validation_macro_f1"],
            candidates[name]["validation_accuracy"],
        ),
    )
    MODEL_SELECTION_PATH.write_text(
        json.dumps(
            {
                "selected_backend": selected_backend,
                "selection_metric": "validation macro F1, then validation accuracy",
                "validation_comparison": comparison,
                "note": (
                    "Validation samples are small; this model selection is exploratory "
                    "and must not be interpreted as reliable generalization."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (MODELS_DIR / "class_mapping.json").write_text(
        json.dumps(class_mapping(), indent=2) + "\n", encoding="utf-8"
    )
    results = {
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "device": "GPU" if devices else "CPU",
        "epochs_requested": epochs,
        "epochs_completed": len(history.history.get("loss", [])),
        "fine_tuning_enabled": fine_tune,
        "fine_tuning_epochs_completed": fine_tuning_epochs,
        "batch_size": batch_size,
        "training_seconds": round(duration, 2),
        "class_counts": counts,
        "validation_metrics": mobile_validation,
        "model_comparison": comparison,
        "selected_backend": selected_backend,
        "history": history.history,
        "pretrained_weights": True,
    }
    (MODELS_DIR / "training_metadata.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    (MODELS_DIR / "training_history.json").write_text(
        json.dumps(history.history, indent=2) + "\n", encoding="utf-8"
    )
    manifest_path = METADATA_DIR / "dataset_manifest.csv"
    manifest_hash = (
        hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        if manifest_path.is_file()
        else None
    )
    dependency_versions = {
        package: version(distribution)
        for package, distribution in {
            "tensorflow": "tensorflow",
            "keras": "keras",
            "numpy": "numpy",
            "opencv": "opencv-python-headless",
            "scikit_learn": "scikit-learn",
            "keras_facenet": "keras-facenet",
        }.items()
    }
    model_metadata = {
        "model_type": selected_backend,
        "model_architecture": (
            "FaceNet 512-dimensional embeddings plus class-balanced linear SVM"
            if selected_backend == "facenet_svm"
            else "ImageNet-pretrained MobileNetV2 with a five-class softmax head"
        ),
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_manifest_sha256": manifest_hash,
        "label_mapping": class_mapping(),
        "preprocessing": {
            "face_detector": "OpenCV Haar Cascade frontal-face detector",
            "face_crop": "Detected bounding box, no alignment",
            "input_size": [224, 224],
            "color_order": "RGB",
            "mobilenetv2_normalization": "MobileNetV2 preprocess_input layer",
            "facenet_input_range": "RGB pixel values in [0, 255]",
        },
        "training_configuration": {
            "random_seed": RANDOM_SEED,
            "epochs_requested": epochs,
            "epochs_completed": results["epochs_completed"],
            "batch_size": batch_size,
            "device": results["device"],
            "fine_tuning": fine_tune,
        },
        "dependency_versions": dependency_versions,
        "rejection_threshold": None,
        "threshold_note": "Set after held-out evaluation calibration.",
    }
    (MODELS_DIR / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Training completed on {results['device']} in {duration:.1f}s; "
        f"best checkpoint: {MODEL_PATH}"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Unfreeze the final 20 MobileNetV2 layers for a separate low-rate stage.",
    )
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, fine_tune=args.fine_tune)


if __name__ == "__main__":
    main()
