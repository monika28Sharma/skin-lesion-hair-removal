import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from common import load_rgb


def to_tensor(img):
    return torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)


class PairDataset(Dataset):
    """Returns (hairy, clean, hair_mask) as float tensors in [0, 1]."""
    def __init__(self, root, part, augment=False):
        idx = pd.read_csv(os.path.join(root, "index.csv"))
        self.df = idx[idx.part == part].reset_index(drop=True)
        self.root, self.augment = root, augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        hairy = load_rgb(os.path.join(self.root, r.hairy), None)
        clean = load_rgb(os.path.join(self.root, r.clean), None)
        mask = load_rgb(os.path.join(self.root, r["mask"]), None)[..., :1]
        if self.augment:  # identical flips for all three
            if np.random.rand() < 0.5:
                hairy, clean, mask = hairy[:, ::-1], clean[:, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                hairy, clean, mask = hairy[::-1], clean[::-1], mask[::-1]
        m = torch.from_numpy((np.ascontiguousarray(mask) > 127).astype(np.float32)).permute(2, 0, 1)
        return to_tensor(np.ascontiguousarray(hairy)), to_tensor(np.ascontiguousarray(clean)), m
