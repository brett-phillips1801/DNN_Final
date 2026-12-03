import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from PIL import Image
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

#Current method of loading and normallizing the image using Pillow
def load_image(image_path, label):
    image_path = image_path.decode()

    image = Image.open(image_path)
    image = np.array(image)
    image = image.astype(np.float32) / 255.0

    label = np.int32(label)
    return image, label

def tf_load_image(image_path, label):
    image, label = tf.numpy_function(
        load_image,
        [image_path, label],
        [tf.float32, tf.int32]
    )

    image.set_shape((96, 96, 3))
    label.set_shape(())

    return image, label

#Creates the Dataset for training and testing
def make_dataset(frame, batch=64, shuffle=False):
    dataset = tf.data.Dataset.from_tensor_slices(
        (
            frame["image_path"].values,
            frame["label"].values.astype(np.int32)
        )
    )

    if shuffle:
        dataset = dataset.shuffle(len(frame))

    dataset = dataset.map(
        tf_load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.batch(batch).prefetch(tf.data.AUTOTUNE)

def make_autoencoder_dataset(frame, batch=64, shuffle=False):
    dataset = make_dataset(frame, batch=batch, shuffle=shuffle)

    dataset = dataset.map(
        lambda images, labels: (
            images,
            {
                "classification": labels,
                "reconstruction": images
            }
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    return dataset.prefetch(tf.data.AUTOTUNE)

def model_builder(input_shape, autoencoder=False):
    #Plain CNN (unchanged)
    if not autoencoder:
        model = tf.keras.Sequential([
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),

            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),

            tf.keras.layers.Flatten(),

            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid")
        ])

        return model

    #CNN with autoencoding: identical encoder (same layers, valid padding) as the plain CNN
    inputs = tf.keras.layers.Input(shape=input_shape)

    encoded = tf.keras.layers.Conv2D(32, (3, 3), activation="relu")(inputs)
    encoded = tf.keras.layers.MaxPooling2D((2, 2))(encoded)

    encoded = tf.keras.layers.Conv2D(64, (3, 3), activation="relu")(encoded)
    encoded = tf.keras.layers.MaxPooling2D((2, 2))(encoded)

    #Classification head (same as plain CNN)
    classified = tf.keras.layers.Flatten()(encoded)
    classified = tf.keras.layers.Dense(64, activation="relu")(classified)
    classification_output = tf.keras.layers.Dense(
        1, activation="sigmoid", name="classification"
    )(classified)

    #Decoder: 22x22 -> 44x44 -> 88x88, then resized back to the 96x96 input size
    decoded = tf.keras.layers.UpSampling2D((2, 2))(encoded)
    decoded = tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu")(decoded)
    decoded = tf.keras.layers.UpSampling2D((2, 2))(decoded)
    decoded = tf.keras.layers.Conv2D(3, (3, 3), padding="same", activation="sigmoid")(decoded)
    reconstruction_output = tf.keras.layers.Resizing(
        input_shape[0], input_shape[1], name="reconstruction"
    )(decoded)

    return tf.keras.Model(
        inputs=inputs,
        outputs={
            "classification": classification_output,
            "reconstruction": reconstruction_output
        }
    )

#Bar chart of how many normal and tumor images are in the train and validation splits
def plot_class_distribution(train_frame, validation_frame, save_path):
    splits = ["Train", "Validation"]
    normal = [(train_frame["label"] == 0).sum(), (validation_frame["label"] == 0).sum()]
    tumor = [(train_frame["label"] == 1).sum(), (validation_frame["label"] == 1).sum()]

    x = np.arange(len(splits))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    normal_bars = ax.bar(x - 0.2, normal, 0.38, label="Normal (0)", color="#257de0")
    tumor_bars = ax.bar(x + 0.2, tumor, 0.38, label="Tumor (1)", color="#f47230")

    for bars in [normal_bars, tumor_bars]:
        for i, bar in enumerate(bars):
            total = normal[i] + tumor[i]
            ax.annotate(f"{int(bar.get_height()):,}\n({bar.get_height() / total:.0%})",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=9, xytext=(0, 3), textcoords="offset points")

    ax.set_xticks(x, splits)
    ax.set_ylabel("Number of images")
    ax.set_title("Class balance in the train and validation splits")
    ax.margins(y=0.18)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

#Grid of example patches for each class, with the 32x32 center region the label describes outlined
def plot_sample_images(frame, save_path, n_per_class=6):
    fig, axes = plt.subplots(2, n_per_class, figsize=(2 * n_per_class, 4.6))

    for row, (label, name) in enumerate([(0, "Normal (0)"), (1, "Tumor (1)")]):
        samples = frame[frame["label"] == label].sample(n_per_class, random_state=42)
        for col, path in enumerate(samples["image_path"]):
            ax = axes[row, col]
            ax.imshow(Image.open(path))
            ax.add_patch(plt.Rectangle((32, 32), 32, 32, fill=False, edgecolor="white", linestyle="--"))
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(name, fontsize=11, fontweight="bold")

    fig.suptitle("Sample patches (dashed box = 32x32 center region the label describes)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

#Confusion matrix with counts and the share of each true class
def plot_confusion_matrix(y_true, y_prob, title, save_path, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    row_share = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    image = ax.imshow(row_share, cmap="Blues", vmin=0, vmax=1)

    for i in range(2):
        for j in range(2):
            color = "white" if row_share[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n{row_share[i, j]:.1%}", ha="center", va="center", color=color, fontsize=11)

    ax.set_xticks([0, 1], ["Normal (0)", "Tumor (1)"])
    ax.set_yticks([0, 1], ["Normal (0)", "Tumor (1)"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{title} (threshold {threshold})")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Share of true class")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

#Histogram of predicted probabilities, split by the true class
def plot_probability_histogram(y_true, y_prob, title, save_path):
    bins = np.linspace(0, 1, 41)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(y_prob[y_true == 0], bins=bins, alpha=0.6, color="#257de0", edgecolor="white", label="True Normal (0)")
    ax.hist(y_prob[y_true == 1], bins=bins, alpha=0.6, color="#f47230", edgecolor="white", label="True Tumor (1)")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1, label="Threshold 0.5")

    ax.set_xlabel("Predicted probability of tumor")
    ax.set_ylabel("Number of images")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

#Original images next to the autoencoder's reconstructions
def plot_reconstructions(ae_model, dataset, save_path, n=8):
    images, _ = next(iter(dataset))
    images = images[:n].numpy()
    outputs = ae_model.predict(images, verbose=0)
    reconstructions = outputs["reconstruction"]
    probabilities = outputs["classification"].ravel()

    fig, axes = plt.subplots(2, n, figsize=(1.9 * n, 4.2))
    for i in range(n):
        axes[0, i].imshow(images[i])
        axes[1, i].imshow(np.clip(reconstructions[i], 0, 1))
        axes[1, i].set_xlabel(f"P(tumor)={probabilities[i]:.2f}", fontsize=8)
        for ax in axes[:, i]:
            ax.set_xticks([])
            ax.set_yticks([])

    axes[0, 0].set_ylabel("Original", fontweight="bold")
    axes[1, 0].set_ylabel("Reconstructed", fontweight="bold")
    fig.suptitle("CNN with Autoencoding: input vs reconstruction")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

#ROC curves for both models on one chart
def plot_roc_comparison(y_true, cnn_prob, cnn_ae_prob, save_path):
    fig, ax = plt.subplots(figsize=(6, 5.5))

    for name, y_prob, color in [("CNN", cnn_prob, "#257de0"), ("CNN with Autoencoding", cnn_ae_prob, "#f47230")]:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{name} (AUC = {roc_auc_score(y_true, y_prob):.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Random guess")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve on the validation set")
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

#Grouped bars comparing the validation metrics of both models
def plot_metric_comparison(cnn_scores, cnn_ae_scores, save_path):
    metrics = list(cnn_scores.keys())
    x = np.arange(len(metrics))

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for scores, offset, name, color in [(cnn_scores, -0.2, "CNN", "#257de0"),
                                        (cnn_ae_scores, 0.2, "CNN with Autoencoding", "#f47230")]:
        bars = ax.bar(x + offset, [scores[m] for m in metrics], 0.38, label=name, color=color)
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(x, metrics)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Validation metrics by model")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

#Histogram of predicted probabilities on the unlabeled test set
def plot_test_predictions(test_prob, save_path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(test_prob, bins=np.linspace(0, 1, 41), color="#257de0", edgecolor="white")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)

    ax.set_xlabel("Predicted probability of tumor")
    ax.set_ylabel("Number of test images")
    ax.set_title(f"Test set predictions ({(test_prob >= 0.5).mean():.1%} predicted tumor at 0.5)")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


#Boolean variable to either train in runtime or load models
USE_PRETRAINED = True

#Base path is indicating where the files are, change as necessary for your data location
base_path = "..\\..\\histopathologic-cancer-detection\\"
df = pd.read_csv(base_path + "train_labels.csv")

train_path = base_path + "train\\"
test_path = base_path + "test\\"

#Folder where all graphs are saved
figure_path = "figures\\"
os.makedirs(figure_path, exist_ok=True)

#Allows DataFrame to have an easily accessible path for all .tif files
df["image_path"] = train_path + df["id"] + ".tif"

#Splitting with random state set
train_df, validation_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

plot_class_distribution(train_df, validation_df, figure_path + "01_class_distribution.png")
plot_sample_images(train_df, figure_path + "02_sample_images.png")

train_dataset = make_dataset(train_df, shuffle=True)
validation_dataset = make_dataset(validation_df)

train_ae_dataset = make_autoencoder_dataset(train_df, shuffle=True)
validation_ae_dataset = make_autoencoder_dataset(validation_df)

def make_metrics():
    return [
        "accuracy",
        tf.keras.metrics.AUC(name="auc"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]

# CNN
if USE_PRETRAINED:
    model = tf.keras.models.load_model("cnn.keras")
    model.summary()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=make_metrics())
else:
    model = model_builder((96, 96, 3))
    model.summary()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=make_metrics())
    history = model.fit(train_dataset, validation_data=validation_dataset, epochs=5)
    model.save("cnn.keras")

results = model.evaluate(validation_dataset, return_dict=True)
print(results)

p, r = results["precision"], results["recall"]
f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

print(f"Precision: {p:.2f}\nRecall: {r:.2f}\nF1-Score: {f1:.2f}")

y_true = validation_df["label"].values
y_prob = model.predict(validation_dataset).ravel()
print("CNN AUC: ", roc_auc_score(y_true, y_prob))

#Kept for the model comparison graphs
cnn_prob = y_prob
cnn_scores = {"Accuracy": results["accuracy"], "Precision": p, "Recall": r,
              "F1-Score": f1, "AUC": roc_auc_score(y_true, y_prob)}

plot_confusion_matrix(y_true, y_prob, "CNN: confusion matrix", figure_path + "03_cnn_confusion_matrix.png")
plot_probability_histogram(y_true, y_prob, "CNN: predicted probabilities by true class",
                           figure_path + "04_cnn_probability_histogram.png")

# CNN with Autoencoding
if USE_PRETRAINED:
    model = tf.keras.models.load_model("cnn_ae.keras")
    model.summary()
    model.compile(
        optimizer="adam",
        loss={
            "classification": "binary_crossentropy",
            "reconstruction": "mse"
        },
        loss_weights={
            "classification": 1.0,
            "reconstruction": 1.0
        },
        metrics={"classification": make_metrics()}
    )
else:
    model = model_builder((96, 96, 3), autoencoder=True)
    model.summary()
    model.compile(
        optimizer="adam",
        loss={
            "classification": "binary_crossentropy",
            "reconstruction": "mse"
        },
        loss_weights={
            "classification": 1.0,
            "reconstruction": 1.0
        },
        metrics={"classification": make_metrics()}
    )
    history = model.fit(train_ae_dataset, validation_data=validation_ae_dataset, epochs=5)
    model.save("cnn_ae.keras")

results = model.evaluate(validation_ae_dataset, return_dict=True)
print(results)

p, r = results["classification_precision"], results["classification_recall"]
f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

print(f"Precision: {p:.2f}\nRecall: {r:.2f}\nF1-Score: {f1:.2f}")

#Classification-only view of the trained model (skips building the reconstructions)
classifier = tf.keras.Model(
    inputs=model.input,
    outputs=model.get_layer("classification").output
)

y_true = validation_df["label"].values
y_prob = classifier.predict(validation_dataset).ravel()
print("CNN with Autoencoding AUC: ", roc_auc_score(y_true, y_prob))

cnn_ae_scores = {"Accuracy": results["classification_accuracy"], "Precision": p, "Recall": r,
                 "F1-Score": f1, "AUC": roc_auc_score(y_true, y_prob)}

plot_confusion_matrix(y_true, y_prob, "CNN with Autoencoding: confusion matrix",
                      figure_path + "05_cnn_ae_confusion_matrix.png")
plot_probability_histogram(y_true, y_prob, "CNN with Autoencoding: predicted probabilities by true class",
                           figure_path + "06_cnn_ae_probability_histogram.png")
plot_reconstructions(model, validation_dataset, figure_path + "07_ae_reconstructions.png")

#Model comparison graphs
plot_roc_comparison(y_true, cnn_prob, y_prob, figure_path + "08_roc_comparison.png")
plot_metric_comparison(cnn_scores, cnn_ae_scores, figure_path + "09_metric_comparison.png")

#Testing and Result Exporting
test_labels = pd.read_csv(base_path + "sample_submission.csv")
test_labels["image_path"] = test_path + test_labels["id"] + ".tif"
test_labels["label"] = 0

test_dataset = make_dataset(test_labels, batch=32)

test_labels["label"] = classifier.predict(test_dataset).ravel()
test_labels[["id", "label"]].to_csv("submission.csv", index=False)

plot_test_predictions(test_labels["label"].values, figure_path + "10_test_predictions.png")