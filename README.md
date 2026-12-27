# 

# \# Deep Learning-Based Hair Removal and Skin Lesion Segmentation

# 

# This repository contains the implementation and experimental protocols

# for dermoscopic hair removal and skin lesion segmentation, including

# the revised experiments, baseline comparisons, ablation studies,

# external validation and statistical analyses.

# 

# \## 1. Datasets

# 

# \### HAM10000

# 

# \- Total images: 10,015

# \- Unique lesions: 7,470

# \- Evaluation: five-fold lesion-grouped cross-validation

# \- Image resolution: 256 x 256 pixels

# \- Random seed: 42

# 

# \### Clean-reference dataset

# 

# \- Candidate images: 1,409

# \- Recorded manual decisions: 596

# \- Accepted clean references: 543

# \- Unique reference lesions: 495

# 

# The released candidate list and manual decision records document

# the reference-selection procedure. Reference images were visually

# screened by the first author and were not independently verified

# by a dermatologist.

# 

# The quantitative hair-removal evaluation uses synthetic hair

# overlaid on these clean reference images.

# 

# \### External validation

# 

# ISIC 2018 Task 1 training images were used as an external evaluation

# dataset for the HAM10000-trained models.

# 

# \- Original images: 2,594

# \- Potential overlap matches excluded: 586

# \- Retained external images: 2,008

# 

# The external models were evaluated without fine-tuning.

# 

# \## 2. Environment

# 

# \- Python 3.9

# \- PyTorch 2.5.1

# \- CUDA 12.1

# \- NVIDIA GeForce RTX 3060 (12 GB)

# 

# Install the required dependencies:

# 

# &#x20;   pip install -r requirements.txt

# 

# Install a CUDA-compatible PyTorch build separately if required.

# 

# The soft colour morphology baseline requires a separate environment

# with softcolor 0.1.1 and compatibility adjustments for NumPy.

# 

# \## 3. Reproducibility records

# 

# \- folds.csv: lesion-level fold assignments

# \- folds\_counts.csv: partition counts

# \- hair\_scores.csv: final clean-reference selection labels

# \- clean\_reference\_candidates.csv: candidate image records

# \- clean\_reference\_decisions.csv: manual verification decisions

# \- isic\_overlap\_exclusions.csv: potential overlap matches

# 

# Use the released folds and clean-reference labels to reproduce the

# reported experiments. Do not overwrite these files by regenerating

# the original data split or automatically selecting a different

# set of clean references.

# 

# \## 4. Proposed hair-removal architecture

# 

# The proposed network consists of two residual CNNs:

# 

# \- DenoiseNet: 40,451 parameters

# \- HairRemovalNet: 77,379 parameters

# \- Total: 117,830 parameters

# 

# The training procedure includes separate optimisation followed by

# joint optimisation of the two sub-networks.

# 

# Architecture: models.py

# 

# Training scripts:

# \- train\_hair.py

# \- train\_hair\_optimized.py

# \- train\_hair\_joint.py

# 

# \## 5. Experimental workflow

# 

# \### A. Generate synthetic hair pairs

# 

# For each fold K (0, 1, 2, 3, 4):

# 

# &#x20;   python build\_pairs.py --images HAM10000\_images --scores hair\_scores.csv --fold K --out pairs/foldK

# 

# Replace HAM10000\_images with the local dataset directory and K

# with the appropriate fold number.

# 

# The synthetic hair generation implementation is provided in

# synth\_hair.py.

# 

# \### B. Train the proposed hair-removal network

# 

# Training is performed separately for each fold, using the

# training and validation partitions associated with that fold.

# 

# The final training schedule consists of four phases:

# 

# 1\. Initial separate optimisation for 100 epochs.

# 2\. Continued separate optimisation with a reduced learning rate.

# 3\. Additional separate optimisation.

# 4\. Joint optimisation for up to 100 additional epochs.

# 

# The final checkpoint is selected using validation PSNR.

# 

# Consult the command-line help for the training scripts:

# 

# &#x20;   python train\_hair.py --help

# &#x20;   python train\_hair\_optimized.py --help

# &#x20;   python train\_hair\_joint.py --help

# 

# \### C. Hair-removal inference and evaluation

# 

# Example for fold 0:

# 

# &#x20;   python infer\_hair.py --ckpt runs/hair\_fold0\_joint/best.pt --pairs pairs/fold0 --out preds/proposed\_joint\_fold0

# 

# &#x20;   python dullrazor.py --pairs pairs/fold0 --out preds/dullrazor\_fold0

# 

# &#x20;   python infer\_soft\_morphology.py --pairs pairs/fold0 --out preds/soft\_morphology\_fold0

# 

# The U-Net baseline implementation is provided in:

# 

# \- unet\_baseline.py

# \- train\_unet\_baseline.py

# \- infer\_unet\_baseline.py

# 

# All methods are evaluated using eval\_hair.py on identical test

# images. Repeat inference and evaluation for all five folds.

# 

# Evaluation metrics:

# \- PSNR

# \- SSIM

# \- MS-SSIM

# \- MSE

# \- Hair-region PSNR

# \- Hair-region MSE

# 

# \### D. Segmentation experiments

# 

# The segmentation implementation is provided in:

# 

# &#x20;   seg\_experiments\_revised.py

# 

# Four input configurations are evaluated:

# 

# | Mode | Input |

# |---|---|

# | raw3 | Original RGB image |

# | hf3 | Hair-removed RGB image |

# | rawraw6 | Duplicated original RGB image |

# | dual6 | Original and hair-removed RGB images |

# 

# Each configuration uses the same lesion-level folds.

# 

# Training settings:

# \- Epochs: 20

# \- Batch size: 16

# \- Learning rate: 0.00002

# \- Image size: 256

# \- Seed: 42

# 

# The hair-removed images for each segmentation fold must be

# generated using the hair-removal checkpoint corresponding

# to that fold.

# 

# \### E. Ablation studies

# 

# The experiments include:

# 

# \- Separate versus joint hair-removal optimisation

# \- Raw versus hair-removed segmentation input

# \- Six-channel input capacity control

# \- Data augmentation

# \- Residual connections

# \- Attention gates

# 

# \### F. External validation

# 

# External overlap screening and evaluation scripts:

# 

# \- isic\_overlap.py

# \- prepare\_external\_isic.py

# \- audit\_external\_isic.py

# \- evaluate\_external\_isic.py

# 

# \### G. Natural-hair evaluation

# 

# Qualitative comparison on 63 naturally hairy images

# representing 63 distinct lesions.

# 

# Scripts:

# 

# \- select\_natural\_hair.py

# \- label\_natural\_hair.py

# \- infer\_natural\_hair.py

# \- plot\_natural\_hair.py

# 

# \### H. Statistical analysis

# 

# &#x20;   python lesion\_statistics.py

# &#x20;   python lesion\_statistics\_ablation.py

# &#x20;   python lesion\_statistics\_comparison.py

# &#x20;   python lesion\_statistics\_unet.py

# &#x20;   python segmentation\_statistics.py

# &#x20;   python final\_segmentation\_statistics.py

# 

# \### I. Computational complexity

# 

# &#x20;   python cost\_comparison.py

# 

# Complexity measures include parameter count, MACs, FLOPs,

# GPU memory consumption and inference latency.

# 

# \## 6. Main results

# 

# \### Hair removal

# 

# | Method | PSNR (dB) | SSIM | MS-SSIM | Hair PSNR (dB) |

# |---|---:|---:|---:|---:|

# | No processing | 17.2447 | 0.6342 | 0.4912 | 8.5580 |

# | DullRazor-style | 32.0609 | 0.9030 | 0.9253 | 30.0431 |

# | Soft colour morphology | 29.6358 | 0.8842 | 0.8949 | 21.6896 |

# | U-Net | 42.7843 | 0.9721 | 0.9915 | 36.1013 |

# | Proposed | 40.6752 | 0.9664 | 0.9835 | 33.2885 |

# 

# The proposed network provides a favourable trade-off between

# restoration quality and model size. It uses approximately 93.88%

# fewer parameters than the evaluated U-Net baseline, although

# the U-Net achieves higher restoration scores.

# 

# \### Segmentation

# 

# | Input | HAM10000 Dice | External ISIC 2018 Dice |

# |---|---:|---:|

# | Raw RGB | 0.926301 | 0.800355 |

# | Hair-removed RGB | 0.925883 | 0.799320 |

# | Duplicated raw RGB | 0.926201 | 0.796881 |

# | Proposed six-channel | 0.926017 | 0.806133 |

# 

# The six-channel input does not significantly improve Dice on

# HAM10000 compared with raw RGB. A small improvement is observed

# on the overlap-screened external ISIC 2018 subset.

# 

# \## 7. Limitations

# 

# \- Quantitative hair-removal evaluation relies on synthetic hair.

# \- Clean-reference selection involves manual visual inspection.

# \- Melanocytic nevi are overrepresented among the clean references.

# \- Patient-level independence cannot be guaranteed.

# \- GAN, diffusion and transformer baselines were not retrained.

# \- Experiments use one training seed per fold.

# \- No prospective clinical validation was performed.

# 

# \## 8. Data availability

# 

# HAM10000:

# https://doi.org/10.7910/DVN/DBW86T

# 

# ISIC Archive:

# https://challenge.isic-archive.com/data/

# 

# The original medical images are not redistributed through this

# repository. Obtain them from their official dataset providers.

# 

# 

