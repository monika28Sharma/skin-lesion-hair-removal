"""Shared helpers: image I/O, seeding, Black Top-Hat hair mask (same settings as Section 4.2.3)."""
import os, random
import numpy as np
import cv2

IMG_SIZE = 256


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_rgb(path, size=IMG_SIZE):
    """Read an image as RGB uint8, resized to size x size with bicubic interpolation."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if size is not None and img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return img


def save_rgb(path, img):
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def save_mask(path, mask):
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    cv2.imwrite(str(path), (mask > 0).astype(np.uint8) * 255)


def blackhat_hair_mask(img_rgb, kernel=17, thresh=10, dilate_iter=2, max_fraction=0.40):
    """Binary hair mask by Black Top-Hat (Eq. 8 of the paper).

    Returns (mask uint8 {0,1}, fraction, rejected). A mask covering more than
    max_fraction of the image is flagged as rejected (the filter mistook the lesion for hair).
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, se)
    _, m = cv2.threshold(bh, thresh, 1, cv2.THRESH_BINARY)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=dilate_iter)
    frac = float(m.mean())
    return m.astype(np.uint8), frac, frac > max_fraction
