import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_COLS = ["Normal", "WMH", "Atrophy", "Old_Lesion", "Special"]

_DEFAULT_SEARCH_PATHS = [
    "/kaggle/input/datasets/trongquoc/labels-split-new/brain_dataset.csv",
    "brain_dataset.csv",
]


class BagDataset(Dataset):
    """Multiple Instance Learning bag dataset for brain MRI classification.

    Each sample represents one patient case (bag) consisting of a variable
    number of 2-D FLAIR slices.  Pre-extracted feature tensors (one row per
    slice) are loaded from disk; raw images are never read at training time.

    The dataset CSV (``dataset_csv``) must contain a ``slide_id`` column and
    one binary column per label class.  The split CSV (``csv_path``) must
    contain a column named after the desired ``split`` (``"train"``,
    ``"val"``, or ``"test"``) with the corresponding case IDs.

    Args:
        csv_path: Path to the fold split CSV file.
        features_dir: Directory containing per-case feature ``.pt`` files.
        split: Which column of the split CSV to load (``"train"`` / ``"val"``
               / ``"test"``).
        dataset_csv: Path to the master label CSV.  If *None*, a set of default
                     paths is searched automatically.
        label_cols: Ordered list of label column names.  Defaults to the
                    five FLAIR pathology classes.
        default_dim: Fallback feature dimension used when a feature file is
                     missing or corrupted.
    """

    def __init__(
        self,
        csv_path: str,
        features_dir: str,
        split: str = "train",
        dataset_csv: str = None,
        label_cols: list = None,
        default_dim: int = 768,
    ) -> None:
        self.features_dir = features_dir
        self.split        = split
        self.label_cols   = label_cols if label_cols is not None else LABEL_COLS
        self.feature_dim  = default_dim

        if dataset_csv is None or not os.path.exists(dataset_csv):
            for p in _DEFAULT_SEARCH_PATHS:
                if os.path.exists(p):
                    dataset_csv = p
                    break

        if dataset_csv is None or not os.path.exists(dataset_csv):
            raise FileNotFoundError(f"Label CSV not found: {dataset_csv}")

        main_df   = pd.read_csv(dataset_csv, encoding="utf-8-sig")
        splits_df = pd.read_csv(csv_path,    encoding="utf-8-sig")

        if split in splits_df.columns:
            slide_ids  = splits_df[split].dropna().astype(str).str.strip().tolist()
            self.data  = main_df[main_df["slide_id"].astype(str).isin(slide_ids)].reset_index(drop=True)
        else:
            print(f"[WARNING] Column '{split}' not found in {csv_path}; using entire dataset.")
            self.data = main_df.reset_index(drop=True)

        self.n_classes = len(self.label_cols)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        row      = self.data.iloc[idx]
        slide_id = str(row["slide_id"])

        # Support both spatial and legacy feature file naming conventions.
        feat_file = os.path.join(self.features_dir, f"{slide_id}_spatial.pt")
        if not os.path.exists(feat_file):
            feat_file = os.path.join(self.features_dir, f"{slide_id}.pt")

        if not os.path.exists(feat_file):
            print(f"[WARNING] Feature file not found: {feat_file}")
            features = torch.zeros(1, self.feature_dim)
        else:
            try:
                data = torch.load(feat_file, weights_only=True)
                if isinstance(data, torch.Tensor):
                    features = data
                elif isinstance(data, dict):
                    features = data["features"]
                else:
                    raise ValueError(f"Unsupported feature format in {feat_file}")

                if isinstance(features, np.ndarray):
                    features = torch.from_numpy(features)
                elif isinstance(features, list):
                    features = torch.tensor(features)

                features = features.float()

                if features.numel() == 0:
                    features = torch.zeros(1, self.feature_dim)
                else:
                    # Keep default_dim in sync with observed data for fallback cases.
                    self.feature_dim = features.shape[-1]

                if features.dim() == 1:
                    features = features.unsqueeze(0)

            except Exception as exc:
                print(f"[ERROR] Failed to load {feat_file}: {exc}")
                features = torch.zeros(1, self.feature_dim)

        try:
            label = torch.tensor(
                [float(row[col]) for col in self.label_cols], dtype=torch.float32
            )
        except KeyError as exc:
            raise KeyError(
                f"Missing label column in dataframe. Required: {self.label_cols}"
            ) from exc

        return features, label, slide_id
