"""Extract ResNet50 image embeddings from the OASIS-1 MRI slices.

Every slice is resized to 224x224, passed through ResNet50 pre-trained on ImageNet
(no classification head, global average pooling) and turned into a 2048-d vector.
Each slice is then joined with the clinical variables of its subject.

Outputs (in --output-dir):
    X_features_oasis.npy   (n_slices, 2048) float32 embeddings
    y_labels_oasis.csv     one row per slice: image path, subject ID, clinical variables, CDR
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tqdm import tqdm

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
ID_LENGTH = 13  # "OAS1_XXXX_MR1"
CLINICAL_COLUMNS = ["ID", "M/F", "Age", "MMSE", "CDR", "eTIV", "nWBV"]
IMAGE_SIZE = (224, 224)


def build_dataset(images_dir: str, clinical_csv: str) -> pd.DataFrame:
    """List every slice and attach the clinical variables of its subject."""
    rows = []
    for root, _dirs, files in os.walk(images_dir):
        for file in files:
            if file.lower().endswith(IMAGE_EXTENSIONS):
                rows.append({"image_path": os.path.join(root, file), "ID": file[:ID_LENGTH]})
    images = pd.DataFrame(rows)
    clinical = pd.read_csv(clinical_csv)[CLINICAL_COLUMNS]
    return pd.merge(images, clinical, on="ID", how="inner")


def load_slice(path: str):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.resize(img, IMAGE_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return preprocess_input(img)


def extract(paths, model, batch_size: int) -> np.ndarray:
    features = []
    for start in tqdm(range(0, len(paths), batch_size)):
        batch = [img for img in (load_slice(p) for p in paths[start:start + batch_size]) if img is not None]
        if batch:
            features.extend(model.predict(np.array(batch), verbose=0))
    return np.array(features)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract ResNet50 embeddings from MRI slices.")
    parser.add_argument("--images-dir", default="data/raw/images")
    parser.add_argument("--clinical-csv", default="data/raw/oasis_cross-sectional.csv")
    parser.add_argument("--output-dir", default="data/features")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None,
                        help="Only process the first N slices (quick smoke test)")
    args = parser.parse_args()

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    dataset = build_dataset(args.images_dir, args.clinical_csv)
    if args.limit:
        dataset = dataset.head(args.limit)
    print(f"Slices linked to a subject: {len(dataset)}")

    model = ResNet50(weights="imagenet", include_top=False, pooling="avg", input_shape=(*IMAGE_SIZE, 3))
    features = extract(dataset["image_path"].values, model, args.batch_size)
    if len(features) != len(dataset):
        raise RuntimeError(f"{len(dataset) - len(features)} slices could not be read: "
                           "features and labels would be misaligned.")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "X_features_oasis.npy", features)
    dataset.to_csv(out / "y_labels_oasis.csv", index=False)
    print(f"Saved {features.shape} features and labels to {out}")


if __name__ == "__main__":
    main()
