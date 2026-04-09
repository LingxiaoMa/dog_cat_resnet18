"""CatDog dataset backed by a pre-split CSV file."""

import pandas as pd
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


CLASS_TO_IDX = {"Cat": 0, "Dog": 1}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


class CatDogDataset(Dataset):
    """
    Reads a CSV with columns [path, label] where label ∈ {0, 1}.
    Each `path` is an absolute path written by prepare_data.py.
    """

    def __init__(self, csv_path: str | Path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])

    @property
    def classes(self):
        return list(CLASS_TO_IDX.keys())
