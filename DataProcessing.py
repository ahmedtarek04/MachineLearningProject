"""
CSE382: Introduction to Machine Learning - Spring 2026
Phase 1 - Data Processing Pipeline
MNIST Binary Classification

This script covers every required data processing step:
  1. Load MNIST and select two classes (binary)
  2. Image normalization (pixel scaling)
  3. Feature extraction: Flattening, PCA, HOG
  4. Handle class imbalance
  5. Feature normalization (StandardScaler)
  6. Train / Validation / Test split

Requirements:
    pip install numpy scikit-learn scikit-image matplotlib
"""

# ─────────────────────────────────────────────
# Imports
# ─────────────────────────────────────────────
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.utils import resample

from skimage.feature import hog
from skimage import exposure

# ─────────────────────────────────────────────
# Configuration — change these as needed
# ─────────────────────────────────────────────
CLASS_A = 3          # First digit  (positive class → label 1)
CLASS_B = 8          # Second digit (negative class → label 0)

VAL_SIZE  = 0.15     # 15% of data for validation
TEST_SIZE = 0.15     # 15% of data for test (applied before val split)

PCA_COMPONENTS = 50  # Number of PCA dimensions to keep

RANDOM_STATE = 42    # For reproducibility


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Load MNIST and filter to two classes
# ══════════════════════════════════════════════════════════════════════════════

def load_binary_mnist(class_a=CLASS_A, class_b=CLASS_B):
    """
    Downloads MNIST (70 000 grayscale images, 28×28 px, 10 digit classes).
    Filters to keep only the two selected digit classes for binary classification.

    WHY: We cannot use all 10 classes in Phase 1. We pick two digits and
         frame the task as: "Is this image digit A or digit B?"

    Returns
    -------
    X : ndarray, shape (N, 784)   — raw flattened pixel values [0, 255]
    y : ndarray, shape (N,)       — binary labels: 1 = class_a, 0 = class_b
    """
    print(f"[1] Loading MNIST (this may take a moment on first run)...")
    # `parser` kwarg was removed in newer sklearn; keep call compatible
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X_all, y_all = mnist.data, mnist.target.astype(int)

    # Keep only rows belonging to the two chosen digit classes
    mask = (y_all == class_a) | (y_all == class_b)
    X = X_all[mask]
    y_raw = y_all[mask]

    # Convert to binary: class_a → 1, class_b → 0
    y = (y_raw == class_a).astype(int)

    print(f"    Selected digits: {class_a} (label=1) and {class_b} (label=0)")
    print(f"    Total samples: {X.shape[0]}  |  Class {class_a}: {y.sum()}  |  Class {class_b}: {(y==0).sum()}")
    return X, y


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Image normalization
# ══════════════════════════════════════════════════════════════════════════════

def normalize_pixels(X):
    """
    Scales raw pixel values from [0, 255] to [0.0, 1.0].

    WHY: Most ML optimizers (gradient descent) work best when input values
         are small and in a similar range. Large input values cause large
         weight updates, making training unstable or very slow.
         Dividing by 255 is the standard way to achieve this for images.

    Parameters
    ----------
    X : ndarray, shape (N, 784)  — raw pixels in [0, 255]

    Returns
    -------
    X_norm : ndarray, shape (N, 784) — pixels in [0.0, 1.0]
    """
    print("\n[2] Normalizing pixel values to [0, 1]...")
    X_norm = X / 255.0
    print(f"    Pixel range before: [{X.min():.0f}, {X.max():.0f}]")
    print(f"    Pixel range after:  [{X_norm.min():.2f}, {X_norm.max():.2f}]")
    return X_norm


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Feature Extraction
# ══════════════════════════════════════════════════════════════════════════════

# ── 3a. Flattening ────────────────────────────────────────────────────────────

def extract_flatten(X_norm):
    """
    Returns pixels as-is (already flattened to 784 features).

    WHY: The simplest baseline. Each pixel is treated as an independent feature.
         Easy to implement but high-dimensional and captures no spatial structure.
         784 features per sample (28×28).

    Parameters
    ----------
    X_norm : ndarray, shape (N, 784)

    Returns
    -------
    X_flat : ndarray, shape (N, 784)
    """
    print("\n[3a] Feature extraction: Flattening")
    print(f"     Feature vector size: {X_norm.shape[1]}")
    return X_norm.copy()


# ── 3b. PCA ───────────────────────────────────────────────────────────────────

def extract_pca(X_norm, n_components=PCA_COMPONENTS):
    """
    Applies Principal Component Analysis to reduce 784 dimensions to
    n_components dimensions while retaining maximum variance.

    WHY: 784 raw pixels contain a lot of redundancy — neighboring pixels are
         highly correlated. PCA finds the directions of maximum variance
         (principal components) and projects the data onto those axes.
         This:
           • Reduces noise and redundancy
           • Speeds up model training significantly
           • Can improve generalization by removing irrelevant variation

    Parameters
    ----------
    X_norm       : ndarray, shape (N, 784)
    n_components : int — number of principal components to keep

    Returns
    -------
    X_pca : ndarray, shape (N, n_components)
    pca   : fitted PCA object (needed to transform new data at test time)
    """
    print(f"\n[3b] Feature extraction: PCA (n_components={n_components})")
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_norm)

    explained = pca.explained_variance_ratio_.sum() * 100
    print(f"     Reduced: 784 → {n_components} features")
    print(f"     Explained variance retained: {explained:.1f}%")
    return X_pca, pca


def plot_pca_variance(pca):
    """
    Plots cumulative explained variance vs. number of components.
    Useful for choosing how many components to keep.
    """
    cumvar = np.cumsum(pca.explained_variance_ratio_) * 100
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, len(cumvar) + 1), cumvar, marker="o", markersize=3)
    plt.axhline(95, color="red", linestyle="--", label="95% variance")
    plt.xlabel("Number of PCA components")
    plt.ylabel("Cumulative explained variance (%)")
    plt.title("PCA: Explained Variance")
    plt.legend()
    plt.tight_layout()
    plt.savefig("pca_variance.png", dpi=150)
    plt.show()
    print("     Saved: pca_variance.png")


# ── 3c. HOG ───────────────────────────────────────────────────────────────────

def extract_hog(X_norm):
    """
    Computes Histogram of Oriented Gradients (HOG) for each image.

    WHY: Raw pixels tell us intensity; HOG tells us shape and edge information.
         HOG divides the image into small cells, computes gradient directions
         (edges) in each cell, and builds a histogram. This captures the
         structural/shape information of digits far better than raw pixels,
         and is more robust to small shifts in position or lighting.

         HOG is especially effective for digit recognition because digits
         are defined by their contours and stroke directions.

    Parameters
    ----------
    X_norm : ndarray, shape (N, 784)  — normalized, flattened images

    Returns
    -------
    X_hog : ndarray, shape (N, hog_feature_dim)
    """
    print("\n[3c] Feature extraction: HOG (Histogram of Oriented Gradients)")

    hog_features = []
    for img_flat in X_norm:
        img_2d = img_flat.reshape(28, 28)   # reshape back to 2D image
        features = hog(
            img_2d,
            orientations=9,          # number of gradient direction bins
            pixels_per_cell=(7, 7),  # each cell is 7×7 pixels
            cells_per_block=(1, 1),  # no block normalization (keep simple)
            feature_vector=True,
        )
        hog_features.append(features)

    X_hog = np.array(hog_features)
    print(f"     Reduced: 784 → {X_hog.shape[1]} HOG features")
    return X_hog


def visualize_hog(X_norm, index=0):
    """Shows a sample image alongside its HOG visualization."""
    img_2d = X_norm[index].reshape(28, 28)
    features, hog_image = hog(
        img_2d, orientations=9, pixels_per_cell=(7, 7),
        cells_per_block=(1, 1), visualize=True
    )
    hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6, 3))
    ax1.imshow(img_2d, cmap="gray"); ax1.set_title("Original"); ax1.axis("off")
    ax2.imshow(hog_image_rescaled, cmap="gray"); ax2.set_title("HOG"); ax2.axis("off")
    plt.tight_layout()
    plt.savefig("hog_visualization.png", dpi=150)
    plt.show()
    print("     Saved: hog_visualization.png")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Handle class imbalance
# ══════════════════════════════════════════════════════════════════════════════

def handle_class_imbalance(X, y, strategy="upsample"):
    """
    Rebalances the dataset so both classes have equal representation.

    WHY: If one class appears much more often than the other, the model will
         learn to always predict the majority class and still get high accuracy.
         For example, if 80% of samples are digit 3, a model that always
         outputs "3" gets 80% accuracy without learning anything useful.
         Balancing forces the model to actually distinguish between classes.

    Strategies
    ----------
    "upsample"   : Randomly duplicate minority-class samples until balanced.
                   Keeps all original data; introduces repetition.
    "downsample" : Randomly remove majority-class samples until balanced.
                   Loses some data but is faster and avoids repetition.

    Parameters
    ----------
    X        : ndarray, shape (N, D)
    y        : ndarray, shape (N,)
    strategy : str — "upsample" or "downsample"

    Returns
    -------
    X_bal : ndarray, balanced feature array
    y_bal : ndarray, balanced label array
    """
    print(f"\n[4] Handling class imbalance (strategy='{strategy}')...")

    count_0 = (y == 0).sum()
    count_1 = (y == 1).sum()
    print(f"    Before — Class 0: {count_0}  |  Class 1: {count_1}")

    # Guard: if one class has zero samples, skip rebalancing (avoid div-by-zero)
    if min(count_0, count_1) == 0:
        print("    One class has zero samples; cannot rebalance. Skipping.")
        return X, y

    imbalance_ratio = max(count_0, count_1) / min(count_0, count_1)
    if imbalance_ratio < 1.1:
        print("    Classes are already balanced (ratio < 1.1). Skipping.")
        return X, y

    X0, y0 = X[y == 0], y[y == 0]
    X1, y1 = X[y == 1], y[y == 1]

    if strategy == "upsample":
        target_n = max(count_0, count_1)
        if count_0 < count_1:
            X0, y0 = resample(X0, y0, replace=True, n_samples=target_n, random_state=RANDOM_STATE)
        else:
            X1, y1 = resample(X1, y1, replace=True, n_samples=target_n, random_state=RANDOM_STATE)

    elif strategy == "downsample":
        target_n = min(count_0, count_1)
        if count_0 > count_1:
            X0, y0 = resample(X0, y0, replace=False, n_samples=target_n, random_state=RANDOM_STATE)
        else:
            X1, y1 = resample(X1, y1, replace=False, n_samples=target_n, random_state=RANDOM_STATE)

    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Use 'upsample' or 'downsample'.")

    X_bal = np.vstack([X0, X1])
    y_bal = np.hstack([y0, y1])

    # Shuffle so classes are not in one big block
    shuffle_idx = np.random.RandomState(RANDOM_STATE).permutation(len(y_bal))
    X_bal, y_bal = X_bal[shuffle_idx], y_bal[shuffle_idx]

    print(f"    After  — Class 0: {(y_bal==0).sum()}  |  Class 1: {(y_bal==1).sum()}")
    return X_bal, y_bal


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Feature normalization (StandardScaler)
# ══════════════════════════════════════════════════════════════════════════════

def normalize_features(X_train, X_val, X_test):
    """
    Standardizes features to zero mean and unit variance using the
    training set statistics ONLY.

    WHY: Even after PCA or HOG, individual features may have very different
         scales. Algorithms like KNN use distance metrics and SVM uses margins
         — both are heavily affected by feature scale. A feature with values
         [0, 1000] will dominate a feature with values [0, 1].
         StandardScaler transforms each feature to: (x - mean) / std

    IMPORTANT: We fit the scaler ONLY on the training set, then apply the
         same transformation to validation and test sets. This is critical —
         fitting on val/test would leak information from those sets.

    Parameters
    ----------
    X_train, X_val, X_test : ndarrays

    Returns
    -------
    X_train_sc, X_val_sc, X_test_sc : scaled ndarrays
    scaler : fitted StandardScaler (save for inference on new data)
    """
    print("\n[5] Feature normalization (StandardScaler)...")
    scaler = StandardScaler()

    X_train_sc = scaler.fit_transform(X_train)   # fit + transform on train
    X_val_sc   = scaler.transform(X_val)          # transform only (no fit)
    X_test_sc  = scaler.transform(X_test)         # transform only (no fit)

    print(f"    Train mean (first feature): {X_train_sc[:, 0].mean():.4f}  (should be ≈ 0)")
    print(f"    Train std  (first feature): {X_train_sc[:, 0].std():.4f}   (should be ≈ 1)")
    return X_train_sc, X_val_sc, X_test_sc, scaler


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Train / Validation / Test split
# ══════════════════════════════════════════════════════════════════════════════

def split_data(X, y, val_size=VAL_SIZE, test_size=TEST_SIZE):
    """
    Splits the data into three non-overlapping sets:

        Train       — used to fit model parameters
        Validation  — used to tune hyperparameters and compare models
        Test        — used ONCE at the very end for final reported results

    WHY: We need the test set to be completely unseen during development.
         If we use it to make decisions (which model to keep, which C to use),
         we overfit to the test set and our final accuracy is misleading.
         The validation set serves as a proxy test set during development.

    Split procedure:
        1. First split off the test set (15%)
        2. From the remaining 85%, split off the validation set (~17.6%)
           so that validation is 15% of the full dataset.

    Parameters
    ----------
    X        : ndarray, shape (N, D)
    y        : ndarray, shape (N,)
    val_size : float — fraction of full dataset for validation
    test_size: float — fraction of full dataset for test

    Returns
    -------
    X_train, X_val, X_test : feature arrays
    y_train, y_val, y_test : label arrays
    """
    print(f"\n[6] Splitting data (train/val/test = "
          f"{1-val_size-test_size:.0%}/{val_size:.0%}/{test_size:.0%})...")

    # First, carve out the test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,              # preserve class ratio in each split
        random_state=RANDOM_STATE
    )

    # From the remaining data, carve out the validation set
    # Adjust fraction so val ends up as val_size of the full dataset
    val_fraction_of_temp = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_fraction_of_temp,
        stratify=y_temp,
        random_state=RANDOM_STATE
    )

    print(f"    Train:      {X_train.shape[0]} samples")
    print(f"    Validation: {X_val.shape[0]} samples")
    print(f"    Test:       {X_test.shape[0]} samples")
    print(f"    Feature dimensions: {X_train.shape[1]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# ══════════════════════════════════════════════════════════════════════════════
# HELPER — Visualize sample images
# ══════════════════════════════════════════════════════════════════════════════

def visualize_samples(X_norm, y, n=10):
    """Plots n sample images from the dataset with their labels."""
    fig, axes = plt.subplots(1, n, figsize=(15, 2))
    indices = np.random.choice(len(y), n, replace=False)
    for ax, idx in zip(axes, indices):
        ax.imshow(X_norm[idx].reshape(28, 28), cmap="gray")
        ax.set_title(f"{'Class A' if y[idx]==1 else 'Class B'}\n(y={y[idx]})", fontsize=8)
        ax.axis("off")
    plt.suptitle("Sample images after normalization", y=1.02)
    plt.tight_layout()
    plt.savefig("sample_images.png", dpi=150)
    plt.show()
    print("     Saved: sample_images.png")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — Run the full pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(feature_method="pca"):
    """
    Runs the complete Phase 1 data processing pipeline.

    Parameters
    ----------
    feature_method : str
        "flatten"  — use raw flattened pixels (784 features)
        "pca"      — use PCA-reduced features (50 features)
        "hog"      — use HOG edge features

    Returns
    -------
    A dictionary containing the processed train/val/test splits,
    the fitted scaler, and the fitted feature extractor (if any).
    """
    print("=" * 60)
    print("  CSE382 Phase 1 — Data Processing Pipeline")
    print(f"  Feature method : {feature_method.upper()}")
    print(f"  Classes        : digit {CLASS_A} vs digit {CLASS_B}")
    print("=" * 60)

    # ── Step 1: Load ──────────────────────────────────────────────
    X_raw, y = load_binary_mnist(CLASS_A, CLASS_B)

    # ── Step 2: Pixel normalization ───────────────────────────────
    X_norm = normalize_pixels(X_raw)

    # Optional: visualize a few samples
    # visualize_samples(X_norm, y, n=10)

    # ── Step 3: Feature extraction ────────────────────────────────
    pca_model = None
    if feature_method == "flatten":
        X_features = extract_flatten(X_norm)
    elif feature_method == "pca":
        X_features, pca_model = extract_pca(X_norm, n_components=PCA_COMPONENTS)
        plot_pca_variance(pca_model)
    elif feature_method == "hog":
        X_features = extract_hog(X_norm)
        visualize_hog(X_norm, index=0)
    else:
        raise ValueError(f"Unknown feature_method='{feature_method}'. "
                         f"Choose from: flatten, pca, hog")

    # ── Step 4: Handle class imbalance ───────────────────────────
    X_features, y = handle_class_imbalance(X_features, y, strategy="upsample")

    # ── Step 5: Train/val/test split (BEFORE scaling!) ────────────
    # We split FIRST, then scale. This prevents data leakage.
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X_features, y)

    # ── Step 6: Feature normalization ─────────────────────────────
    X_train, X_val, X_test, scaler = normalize_features(X_train, X_val, X_test)

    print("\n" + "=" * 60)
    print("  Pipeline complete! Data is ready for model training.")
    print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape}  y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape}  y_test:  {y_test.shape}")
    print("=" * 60)

    return {
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
        "scaler":  scaler,
        "pca":     pca_model,   # None if method != "pca"
        "feature_method": feature_method,
    }


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Change feature_method to "flatten", "pca", or "hog"
    data = run_pipeline(feature_method="hog")

    # Access splits like this:
    # X_train, y_train = data["X_train"], data["y_train"]
    # X_val,   y_val   = data["X_val"],   data["y_val"]
    # X_test,  y_test  = data["X_test"],  data["y_test"]
    # Then pass these to your model implementations.