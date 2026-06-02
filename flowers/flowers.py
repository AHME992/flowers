from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tensorflow.keras import applications

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_PATH = r"C:\Users\munth\Downloads\dataset flowers\train"
TEST_PATH = r"C:\Users\munth\Downloads\dataset flowers\test"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

CUSTOM_IMAGE_SIZE = (64, 64)
VGG_IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123
VALIDATION_SPLIT = 0.2
EPOCHS = 10

AUTOTUNE = tf.data.AUTOTUNE


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_custom_cnn(num_classes: int, image_size: tuple[int, int]) -> tf.keras.Model:
    """Custom CNN built with the Functional API (full summary support)."""
    inputs = tf.keras.Input(shape=(*image_size, 3), name="input")
    x = tf.keras.layers.Conv2D(32, (3, 3), activation="relu", name="conv1")(inputs)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="max_pool1")(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", name="conv2")(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), name="max_pool2")(x)
    x = tf.keras.layers.Flatten(name="flatten")(x)
    x = tf.keras.layers.Dense(1024, activation="relu", name="fc")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="output")(x)
    return tf.keras.Model(inputs, outputs, name="FlowerClassifier")


def build_vgg_model(num_classes: int, image_size: tuple[int, int]) -> tf.keras.Model:
    base = applications.VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=(*image_size, 3),
    )
    base.trainable = False
    return tf.keras.Sequential(
        [
            base,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(256, activation="relu"),
            tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="VGG16_FlowerClassifier",
    )


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
def ensure_output_dir():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def count_images_per_class(root: Path) -> dict[str, int]:
    return {
        d.name: len([f for f in d.iterdir() if is_image(f)])
        for d in sorted(p for p in root.iterdir() if p.is_dir())
    }


def count_flat_images(root: Path) -> int:
    return len([f for f in root.iterdir() if f.is_file() and is_image(f)])


def test_folder_has_class_subdirs(root: Path) -> bool:
    return any(p.is_dir() for p in root.iterdir())


def load_labeled_datasets(image_size: tuple[int, int]):
    """Train/validation from train/; labeled test set if test/ has class subfolders."""
    common = dict(
        seed=SEED,
        image_size=image_size,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        **common,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_PATH,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        **common,
    )
    labeled_test_ds = None
    if test_folder_has_class_subdirs(Path(TEST_PATH)):
        labeled_test_ds = tf.keras.utils.image_dataset_from_directory(
            TEST_PATH,
            shuffle=False,
            **common,
        )
    return train_ds, val_ds, labeled_test_ds


def load_unlabeled_test_dataset(image_size: tuple[int, int]):
    """Load flat test/ folder (images only, no labels)."""
    paths = sorted(
        str(p)
        for p in Path(TEST_PATH).iterdir()
        if p.is_file() and is_image(p)
    )
    if not paths:
        return None, []

    def load_and_resize(path: tf.Tensor):
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, image_size)

    ds = (
        tf.data.Dataset.from_tensor_slices(paths)
        .map(load_and_resize, num_parallel_calls=AUTOTUNE)
        .batch(BATCH_SIZE)
    )
    return ds, [Path(p).name for p in paths]


def normalize_dataset(ds, labeled=True, shuffle=False):
    norm = tf.keras.layers.Rescaling(1.0 / 255)
    if labeled:
        ds = ds.map(lambda x, y: (norm(x), y), num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(norm, num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(1000, seed=SEED)
    return ds.prefetch(AUTOTUNE)


def prepare_labeled_datasets(train_ds, val_ds, eval_ds):
    train_ds = normalize_dataset(train_ds, labeled=True, shuffle=True)
    val_ds = normalize_dataset(val_ds, labeled=True)
    eval_ds = normalize_dataset(eval_ds, labeled=True)
    return train_ds, val_ds, eval_ds


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def print_section(title: str):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def print_dataset_overview(
    train_counts,
    test_counts,
    test_flat_count,
    test_labeled,
    train_path,
    test_path,
):
    print_section("DATASET OVERVIEW")
    print(f"Train path: {train_path}")
    print(f"Test path:  {test_path}")
    class_names = sorted(train_counts.keys())
    print(f"Number of classes: {len(class_names)}")
    print(f"Class names: {class_names}")

    train_total = sum(train_counts.values())
    print(f"\nTrain folder — total images: {train_total}")
    for name in class_names:
        c = train_counts[name]
        print(f"  {name}: {c} ({100 * c / train_total:.1f}%)")

    if test_labeled and test_counts:
        test_total = sum(test_counts.values())
        print(f"\nTest folder (labeled) — total images: {test_total}")
        for name in class_names:
            c = test_counts.get(name, 0)
            print(f"  {name}: {c} ({100 * c / test_total:.1f}%)")
    else:
        print(f"\nTest folder (unlabeled, flat layout) — total images: {test_flat_count}")
        print("  Labels unavailable — metrics use validation hold-out from train/")


def print_data_loading_complete(
    train_ds,
    val_ds,
    class_names,
    image_size,
    eval_set_name,
    labeled_test_ds=None,
    unlabeled_test_ds=None,
    unlabeled_count=0,
):
    print_section("DATA LOADING COMPLETE")
    print(f"Classes (label order): {class_names}")
    print(f"Image size: {image_size[0]}x{image_size[1]} | Batch size: {BATCH_SIZE}")
    print(
        f"Train/val split: {int((1 - VALIDATION_SPLIT) * 100)}% train / "
        f"{int(VALIDATION_SPLIT * 100)}% val (from train folder)"
    )
    print(f"Evaluation set for metrics: {eval_set_name}")
    if labeled_test_ds is not None:
        print("Labeled test set: loaded from test/ class subfolders")
    elif unlabeled_count:
        print(f"Unlabeled test set: {unlabeled_count} images from test/ (predictions only)")
    print(f"Train batches: {tf.data.experimental.cardinality(train_ds).numpy()}")
    print(f"Val batches:   {tf.data.experimental.cardinality(val_ds).numpy()}")
    if labeled_test_ds is not None:
        print(f"Labeled test batches: {tf.data.experimental.cardinality(labeled_test_ds).numpy()}")
    if unlabeled_test_ds is not None:
        print(f"Unlabeled test batches: {tf.data.experimental.cardinality(unlabeled_test_ds).numpy()}")
    print("Normalization: pixel values scaled to [0, 1]")


def plot_sample_images(train_root: Path, class_names):
    fig, axes = plt.subplots(1, len(class_names), figsize=(3 * len(class_names), 3))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, class_names):
        img_path = next((p for p in (train_root / name).iterdir() if is_image(p)), None)
        if img_path is None:
            ax.set_title(f"{name}\n(no image)")
        else:
            ax.imshow(plt.imread(img_path))
            ax.set_title(name)
        ax.axis("off")
    plt.suptitle("Sample Images per Class (Train)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_sample_images.png", dpi=150)
    plt.close()


def plot_class_distribution(train_counts, test_counts, test_labeled):
    class_names = sorted(train_counts.keys())
    train_vals = [train_counts[n] for n in class_names]

    if test_labeled and test_counts:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        test_vals = [test_counts.get(n, 0) for n in class_names]
        sns.barplot(x=class_names, y=train_vals, ax=axes[0, 0], palette="viridis")
        axes[0, 0].set_title("Train Folder — Bar Chart")
        axes[0, 0].tick_params(axis="x", rotation=45)
        axes[0, 1].pie(train_vals, labels=class_names, autopct="%1.1f%%", startangle=140)
        axes[0, 1].set_title("Train Folder — Pie Chart")
        sns.barplot(x=class_names, y=test_vals, ax=axes[1, 0], palette="magma")
        axes[1, 0].set_title("Test Folder — Bar Chart")
        axes[1, 0].tick_params(axis="x", rotation=45)
        axes[1, 1].pie(test_vals, labels=class_names, autopct="%1.1f%%", startangle=140)
        axes[1, 1].set_title("Test Folder — Pie Chart")
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        sns.barplot(x=class_names, y=train_vals, ax=axes[0], palette="viridis")
        axes[0].set_title("Train Folder — Bar Chart")
        axes[0].tick_params(axis="x", rotation=45)
        axes[1].pie(train_vals, labels=class_names, autopct="%1.1f%%", startangle=140)
        axes[1].set_title("Train Folder — Pie Chart")

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_class_distribution.png", dpi=150)
    plt.close()


def plot_history(history, title_prefix, filename):
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, h["loss"], label="Train Loss")
    ax1.plot(epochs, h["val_loss"], label="Val Loss")
    ax1.set_title(f"{title_prefix} — Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()
    ax2.plot(epochs, h["accuracy"], label="Train Accuracy")
    ax2.plot(epochs, h["val_accuracy"], label="Val Accuracy")
    ax2.set_title(f"{title_prefix} — Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def train_model(model, train_ds, val_ds, title, history_file, learning_rate=None):
    print_section(f"{title.upper()} MODEL ARCHITECTURE")
    model.summary()
    compile_kwargs = dict(
        optimizer="adam" if learning_rate is None else tf.keras.optimizers.Adam(learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.compile(**compile_kwargs)
    print(f"\n--- {title.upper()} TRAINING ---")
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=1)
    plot_history(history, title, history_file)
    print(f"Saved: {OUTPUT_DIR / history_file}")
    return history


def get_predictions(model, dataset):
    y_true, y_pred = [], []
    for images, labels in dataset:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))
    return np.array(y_true), np.array(y_pred)


def get_unlabeled_predictions(model, dataset):
    y_pred = []
    for images in dataset:
        probs = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(probs, axis=1))
    return np.array(y_pred)


def evaluate_model(y_true, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {"Model": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}


def plot_confusion_matrix(y_true, y_pred, class_names, title, filename):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False
    )
    ax.set_title(f"Confusion Matrix — {title}")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def plot_comparison_bar(metrics_custom, metrics_vgg, eval_set_name):
    keys = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, [metrics_custom[k] for k in keys], width, label="Custom CNN")
    ax.bar(x + width / 2, [metrics_vgg[k] for k in keys], width, label="VGGNet")
    ax.set_xticks(x)
    ax.set_xticklabels(keys)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(f"Model Performance Comparison ({eval_set_name})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "08_model_comparison_bar.png", dpi=150)
    plt.close()


def show_sample_predictions(model, dataset, class_names, title, filename, n=6, labeled=True):
    if labeled:
        images, labels = next(iter(dataset))
        n = min(n, len(images))
        images, labels = images[:n], labels[:n]
        pred_idx = np.argmax(model.predict(images, verbose=0), axis=1)
        true_idx = np.argmax(labels.numpy(), axis=1)
    else:
        images = next(iter(dataset))[: min(n, BATCH_SIZE)]
        n = len(images)
        pred_idx = np.argmax(model.predict(images, verbose=0), axis=1)
        true_idx = None

    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for i in range(n):
        ax = np.atleast_1d(axes).flat[i]
        ax.imshow(np.clip(images[i].numpy(), 0, 1))
        if labeled:
            color = "green" if pred_idx[i] == true_idx[i] else "red"
            ax.set_title(
                f"True: {class_names[true_idx[i]]}\nPred: {class_names[pred_idx[i]]}",
                color=color,
                fontsize=10,
            )
        else:
            ax.set_title(f"Pred: {class_names[pred_idx[i]]}", fontsize=10)
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def save_test_submission(filenames, pred_indices, class_names, path):
    pd.DataFrame({
        "filename": filenames,
        "prediction": [class_names[i] for i in pred_indices],
    }).to_csv(path, index=False)


def print_final_summary(
    class_names,
    train_total,
    test_total,
    comparison_df,
    metrics_custom,
    metrics_vgg,
    eval_set_name,
    unlabeled_test_count,
):
    best = comparison_df.loc[comparison_df["Accuracy"].idxmax()]
    print_section("FINAL PROJECT SUMMARY")
    print(f"Dataset: {train_total} train-folder images, {test_total} test-folder images.")
    if unlabeled_test_count:
        print(f"Unlabeled test images (flat test/): {unlabeled_test_count}")
    print(f"Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"Custom CNN: {EPOCHS} epochs @ {CUSTOM_IMAGE_SIZE[0]}x{CUSTOM_IMAGE_SIZE[1]}")
    print(f"VGGNet:     {EPOCHS} epochs @ {VGG_IMAGE_SIZE[0]}x{VGG_IMAGE_SIZE[1]} (ImageNet weights)")
    print(f"{eval_set_name} accuracy — Custom CNN: {metrics_custom['Accuracy'] * 100:.2f}%")
    print(f"{eval_set_name} accuracy — VGGNet:     {metrics_vgg['Accuracy'] * 100:.2f}%")
    print(f"Best model: {best['Model']} ({best['Accuracy'] * 100:.2f}% accuracy)")
    print(f"Outputs saved to: {OUTPUT_DIR}")


def setup_datasets(image_size):
    """Load, normalize, and return train/val/eval/unlabeled datasets for one image size."""
    train_ds, val_ds, labeled_test = load_labeled_datasets(image_size)
    unlabeled_ds, filenames = load_unlabeled_test_dataset(image_size)
    eval_ds = labeled_test if labeled_test is not None else val_ds
    eval_set_name = "Test set" if labeled_test is not None else "Validation set"
    train_ds, val_ds, eval_ds = prepare_labeled_datasets(train_ds, val_ds, eval_ds)
    if unlabeled_ds is not None:
        unlabeled_ds = normalize_dataset(unlabeled_ds, labeled=False)
    return train_ds, val_ds, eval_ds, unlabeled_ds, filenames, eval_set_name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ensure_output_dir()
    train_root, test_root = Path(TRAIN_PATH), Path(TEST_PATH)

    train_counts = count_images_per_class(train_root)
    test_labeled = test_folder_has_class_subdirs(test_root)
    test_counts = count_images_per_class(test_root) if test_labeled else None
    test_flat_count = count_flat_images(test_root) if not test_labeled else 0

    print_dataset_overview(
        train_counts, test_counts, test_flat_count, test_labeled, TRAIN_PATH, TEST_PATH
    )
    plot_sample_images(train_root, sorted(train_counts.keys()))
    plot_class_distribution(train_counts, test_counts, test_labeled)
    print(f"\nSaved: {OUTPUT_DIR / '01_sample_images.png'}")
    print(f"Saved: {OUTPUT_DIR / '02_class_distribution.png'}")

    class_names = sorted(train_counts.keys())
    num_classes = len(class_names)

    # Custom CNN (64x64)
    print("\nLoading Custom CNN datasets...")
    train_c, val_c, eval_c, unlabeled_c, fn_c, eval_set_name = setup_datasets(CUSTOM_IMAGE_SIZE)
    print_data_loading_complete(
        train_c, val_c, class_names, CUSTOM_IMAGE_SIZE, eval_set_name,
        unlabeled_test_ds=unlabeled_c, unlabeled_count=test_flat_count,
    )
    custom_model = build_custom_cnn(num_classes, CUSTOM_IMAGE_SIZE)
    train_model(custom_model, train_c, val_c, "Custom CNN", "03_custom_cnn_history.png")

    # VGGNet (224x224)
    print("\nLoading VGGNet datasets...")
    train_v, val_v, eval_v, unlabeled_v, fn_v, _ = setup_datasets(VGG_IMAGE_SIZE)
    vgg_model = build_vgg_model(num_classes, VGG_IMAGE_SIZE)
    train_model(vgg_model, train_v, val_v, "VGGNet", "04_vggnet_history.png", learning_rate=1e-4)

    # Evaluation & comparison
    print_section(f"MODEL PERFORMANCE COMPARISON ({eval_set_name.upper()})")
    y_true_c, y_pred_c = get_predictions(custom_model, eval_c)
    y_true_v, y_pred_v = get_predictions(vgg_model, eval_v)
    metrics_custom = evaluate_model(y_true_c, y_pred_c, "Custom CNN")
    metrics_vgg = evaluate_model(y_true_v, y_pred_v, "VGGNet")

    comparison_df = pd.DataFrame([metrics_custom, metrics_vgg])
    display_df = comparison_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1"]:
        display_df[col] = display_df[col].apply(lambda v: f"{v * 100:.2f}%")
    print(display_df.to_string(index=False))
    comparison_df.to_csv(OUTPUT_DIR / "05_model_comparison.csv", index=False)
    print(f"\nSaved: {OUTPUT_DIR / '05_model_comparison.csv'}")

    print("\n--- Classification Report: Custom CNN ---")
    print(classification_report(y_true_c, y_pred_c, target_names=class_names))
    print("\n--- Classification Report: VGGNet ---")
    print(classification_report(y_true_v, y_pred_v, target_names=class_names))

    plot_confusion_matrix(y_true_c, y_pred_c, class_names, "Custom CNN", "06_cm_custom.png")
    plot_confusion_matrix(y_true_v, y_pred_v, class_names, "VGGNet", "07_cm_vgg.png")
    plot_comparison_bar(metrics_custom, metrics_vgg, eval_set_name)

    show_sample_predictions(
        custom_model, eval_c, class_names,
        f"Custom CNN — Sample Predictions ({eval_set_name})",
        "09_sample_predictions_custom_eval.png",
    )
    show_sample_predictions(
        vgg_model, eval_v, class_names,
        f"VGGNet — Sample Predictions ({eval_set_name})",
        "09_sample_predictions_vgg_eval.png",
    )

    if unlabeled_c is not None:
        print("\n--- Predictions on unlabeled test/ folder ---")
        save_test_submission(
            fn_c, get_unlabeled_predictions(custom_model, unlabeled_c),
            class_names, OUTPUT_DIR / "10_test_predictions_custom_cnn.csv",
        )
        save_test_submission(
            fn_v, get_unlabeled_predictions(vgg_model, unlabeled_v),
            class_names, OUTPUT_DIR / "10_test_predictions_vggnet.csv",
        )
        print(f"Saved: {OUTPUT_DIR / '10_test_predictions_custom_cnn.csv'}")
        print(f"Saved: {OUTPUT_DIR / '10_test_predictions_vggnet.csv'}")
        show_sample_predictions(
            custom_model, unlabeled_c, class_names,
            "Custom CNN — Sample Predictions (Unlabeled Test Folder)",
            "09_sample_predictions_custom_test.png", labeled=False,
        )
        show_sample_predictions(
            vgg_model, unlabeled_v, class_names,
            "VGGNet — Sample Predictions (Unlabeled Test Folder)",
            "09_sample_predictions_vgg_test.png", labeled=False,
        )

    test_total = sum(test_counts.values()) if test_counts else test_flat_count
    print_final_summary(
        class_names, sum(train_counts.values()), test_total,
        comparison_df, metrics_custom, metrics_vgg, eval_set_name, test_flat_count,
    )
