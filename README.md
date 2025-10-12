# 🌿 MCFNet: Multi-Scale Cross-Frequency Network for Crop Nutrient Deficiency Recognition

[![Paper](https://img.shields.io/badge/Paper-Preprint-lightgrey)](#)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red.svg)](https://pytorch.org/)

This repository hosts the implementation of **MCFNet**, a *Multi-Scale Cross-Frequency Network* designed for accurate recognition of crop nutrient deficiencies from RGB leaf images.  
The method integrates **spectral-domain modeling**, **multi-scale attention**, and **contrastive regularization** to enhance robustness and interpretability in agricultural visual diagnosis.

> 🧪 *This work is under peer review. Only partial source code and demonstration scripts are currently provided.*

---

## 🔍 Overview

<div align="center">
  <img src="assets/architecture.png" width="600">
  <p><em>Figure: Simplified overview of the MCFNet architecture.</em></p>
</div>

**MCFNet** introduces three key innovations:
1. **Spectral-Guided Convolution (SGC)** — learns adaptive frequency filters to capture subtle spectral cues.
2. **Hierarchical Frequency Selector (HFS)** — employs cross-scale attention to integrate fine-to-coarse frequency features.
3. **Frequency-domain Contrastive Regularization (FCR)** — enhances class separability by contrasting frequency-domain representations.

---

## 📂 Repository Structure


