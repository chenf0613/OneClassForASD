# OneClassForASD

This repository contains the official PyTorch implementation for the MICCAI 2026 work **OneClass4ASD: Autism Spectrum Disorder Screening via One-class Classifier**.

The pipeline is designed for ASD screening using eye-tracking fixation data and image-based saliency modeling. The overall workflow consists of two stages:

1. **FoFNet training** to learn fixation prediction from images.
2. **One-class decision model** to perform ASD vs. normal screening using DeepSVDD-based feature modeling.

---

## Overview

The project uses a two-stage framework:

- **Stage 1: Fixation prediction (FoFNet)**
  - The model learns to predict fixation maps from input images.
  - The training script is [train_FoFNet.py](train_FoFNet.py).

- **Stage 2: One-class classification (DeepSVDD)**
  - The trained FoFNet is used to extract discriminative features.
  - The decision script is [main_decision.py](main_decision.py).

This approach is intended for ASD screening by modeling normal/atypical gaze behavior under a one-class learning paradigm.

---

