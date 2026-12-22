"""Run a trained hair-removal checkpoint on a folder or on the test pairs.

Usage (test pairs, for evaluation):
  python infer_hair.py --ckpt runs/hair_fold0/best.pt --pairs pairs/fold0 --out preds/proposed_fold0
Usage (all HAM10000 images, hair-free inputs for segmentation of fold k):
  python infer_hair.py --ckpt runs/hair_fold0/best.pt --images HAM10000_images --out hairfree/fold0
For segmentation, fold k must use the checkpoint trained for fold k, so the hair-removal
network has never seen that fold's test lesions.
"""
import argparse, os, glob
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from common import load_rgb, save_rgb
from models import DenoiseNet, HairRemovalNet, HairPipeline


def load_pipeline(ckpt, dev):
    c = torch.load(ckpt, map_location=dev)
    dn, hr = DenoiseNet(), HairRemovalNet()
    dn.load_state_dict(c["denoise"]); hr.load_state_dict(c["hair"])
    return HairPipeline(dn, hr).to(dev).eval()


@torch.no_grad()
def run(model, img, dev):
    x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(dev)
    y = model(x)[0].permute(1, 2, 0).cpu().numpy()
    return np.round(y * 255).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pairs", help="pairs folder; runs on its test part, keeps file names")
    g.add_argument("--images", help="folder of .jpg/.png images")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_pipeline(a.ckpt, dev)
    if a.pairs:
        idx = pd.read_csv(os.path.join(a.pairs, "index.csv"))
        items = [(os.path.join(a.pairs, h), os.path.basename(h)) for h in idx[idx.part == "test"].hairy]
    else:
        files = sorted(glob.glob(os.path.join(a.images, "*.jpg")) + glob.glob(os.path.join(a.images, "*.png")))
        items = [(f, os.path.splitext(os.path.basename(f))[0] + ".png") for f in files]
    for src, name in tqdm(items):
        save_rgb(os.path.join(a.out, name), run(model, load_rgb(src), dev))
