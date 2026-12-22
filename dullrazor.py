"""DullRazor-style classical baseline (Lee et al. 1997), re-run on the same synthetic test set.

Black-hat detection on the grey image, threshold, dilation, then inpainting (Telea).
This gives a baseline evaluated under exactly the same protocol as the proposed network.

Usage:
  python dullrazor.py --pairs pairs/fold0 --out preds/dullrazor_fold0
"""
import argparse, os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from common import load_rgb, save_rgb


def dullrazor(img_rgb, kernel=17, thresh=10, radius=3):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel)))
    _, m = cv2.threshold(bh, thresh, 255, cv2.THRESH_BINARY)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, m, radius, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    idx = pd.read_csv(os.path.join(a.pairs, "index.csv"))
    for h in tqdm(idx[idx.part == "test"].hairy):
        save_rgb(os.path.join(a.out, os.path.basename(h)), dullrazor(load_rgb(os.path.join(a.pairs, h), None)))
