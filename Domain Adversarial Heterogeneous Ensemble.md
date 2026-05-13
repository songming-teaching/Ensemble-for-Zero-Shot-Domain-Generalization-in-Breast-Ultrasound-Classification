**Domain Adversarial Heterogeneous Ensemble for Zero-Shot Domain Generalization in Breast Ultrasound Classification**

This repository contains code for the paper "Domain Adversarial Heterogeneous Ensemble for Zero-Shot Domain Generalization in Breast Ultrasound Classification".

We propose a heterogeneous domain adversarial ensemble framework for zero-shot binary malignancy classification of breast ultrasound images. The framework integrates five architecturally distinct neural networks—spanning attention-driven vision transformers and frequency-aware convolutional models—each equipped with dedicated domain adversarial branches and trained under a progressive three-round curriculum. By explicitly suppressing reliance on device-specific image characteristics, the ensemble achieves robust generalization across multi-center cohorts without requiring any target-domain fine-tuning.



Key Features

Heterogeneous Ensemble: Five diverse backbone architectures (Swin Transformer, DenseNet121-SE, ResNet50-CBAM, FDNet with Haar Wavelet, EfficientNetV2-S) provide complementary feature representations.



Domain-Adversarial Training: Gradient Reversal Layers (GRL) enforce domain-invariant feature extraction, suppressing hospital-specific imaging artifacts.



Frequency-Domain Network (FDNet): Two-dimensional discrete Haar wavelet transform explicitly isolates low-frequency morphological structures from high-frequency speckle noise.



Three-Round Curriculum: Progressive training protocol (ERM initialization → adversarial alignment → genetic algorithm ensemble calibration) ensures stable convergence.



Zero-Shot Generalization: Evaluated on extreme domain shifts, including RF signal-reconstructed OASBUD images, without any fine-tuning.





Contents

round3.py — Main training and evaluation script (Round 3: BUS-UCLM as target domain)

oasbud.py — OASBUD data extraction and preprocessing

data/ — Dataset directory (BUSI, BUSBRA, BUS-UCLM, OASBUD)



License

This project is licensed under the MIT License. See the LICENSE file for details.



Note that the datasets (BUSI, BUSBRA, BUS-UCLM, OASBUD) are subject to their own licenses and must be obtained from their respective sources.

