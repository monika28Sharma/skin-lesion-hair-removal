# Hair-removal retraining with synthetic hair

This code answers Reviewer 2 comment 2 and Reviewer 3 comments 9 and 10. The hair-removal
network is trained and scored against **clean** reference images, not against the hairy input.

Tested parts: fold split, clean-image selection, synthetic hair, pair building, DullRazor
baseline and evaluation were run on dummy data. The PyTorch scripts (`train_hair.py`,
`infer_hair.py`, `cost.py`) were written to the architecture in Table 4 (parameter counts
match exactly: 40,451 and 77,379) but were **not run here** (no PyTorch in my environment).
Run `python models.py` first to confirm the parameter counts on your machine.

## Install
    pip install -r requirements.txt

## Run order (repeat steps 3 to 6 for folds 0 to 4)

| Step | Command | Goes into |
|---|---|---|
| 1 | `python make_folds.py --metadata HAM10000_metadata.csv --out folds.csv` (or `--existing your_folds.csv` to check your own split) | Table 3, Section 4.1.1 |
| 2 | `python select_clean.py --images HAM10000_images --folds folds.csv --out hair_scores.csv` | Section 4.2.4 threshold, Table 3 |
| 3 | `python build_pairs.py --images HAM10000_images --scores hair_scores.csv --fold K --out pairs/foldK` | Table 3 hair-removal row |
| 4 | `python train_hair.py --pairs pairs/foldK --out runs/hair_foldK` | Figure 6 (log.csv) |
| 5 | `python infer_hair.py --ckpt runs/hair_foldK/best.pt --pairs pairs/foldK --out preds/proposed_foldK` and `python dullrazor.py --pairs pairs/foldK --out preds/dullrazor_foldK` | |
| 6 | `python eval_hair.py --pairs pairs/foldK --method Proposed=preds/proposed_foldK --method DullRazor=preds/dullrazor_foldK --out results/hair_foldK` | |
| 7 | `python eval_hair.py --pool results/hair_fold*/per_image.csv --out results/hair_all` | Table 6, Section 5.1, abstract |
| 8 | `python infer_hair.py --ckpt runs/hair_foldK/best.pt --images HAM10000_images --out hairfree/foldK` | hair-free inputs for segmentation fold K |
| 9 | Re-run your segmentation (Table 7 proposed column, Table 11 rows 5 and 7) with `hairfree/foldK` for fold K | Tables 7, 11 |
| 10 | `python cost.py --ckpt runs/hair_fold0/best.pt --seg yourmodule:YourModel --seg-kwargs '{"in_channels": 6}'` | Table 9 latency column |
| 11 | `python isic_overlap.py --isic ISIC2018_Task1_images --ham HAM10000_images` | Section 4.1.2, Table 3, Table 10 |
| 12 | `python plot_figures.py fig5/fig6/fig7 ...` | Figures 5, 6, 7 |

## Points to watch
- **Threshold in step 2.** HAM10000 pigment networks can trigger the Black Top-Hat filter, so 0.5% may
  leave too few clean images. Aim for about 500 to 1,500. Raise the threshold if needed, look at a
  sample by eye, list the rejects in `--reject-list`, and report the final threshold and count.
- **One hair-removal model per fold.** Fold K's segmentation must use `hairfree/foldK` made by the
  model trained for fold K. Otherwise the hair-removal network has seen that fold's test lesions.
- **DenoiseNet target changed.** Training DenoiseNet against its own input (the original Eq. 2)
  teaches it the identity map. Here its input is the hairy image plus Gaussian noise and its target
  is the noise-free hairy image. The revised manuscript describes it this way (Section 3.2).
- **Synthetic-hair settings** used by default (report them in Section 4.2.4, or your own if you
  change them): 5 to 40 hairs per image; chord length 0.4 to 1.3 of the image side; thickness 1, 2
  or 3 px with probabilities 0.5, 0.35, 0.15; opacity 0.7 to 1.0; curvature offset up to 0.15 of the
  length; colour per image black, dark brown, brown or blond with probabilities 0.45, 0.30, 0.15, 0.10.
- **Other baselines.** To re-run El-Shafai et al. or a diffusion model, save its outputs on the same
  `pairs/foldK/test/hairy` images with the same file names and add `--method Name=folder` in step 6.
- **If the six-channel model still shows no gain** after step 9, report that honestly. The revised
  manuscript is written so that either outcome can be stated without rewriting the method.
