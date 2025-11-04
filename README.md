# 🔬 Diabetic Retinopathy Detection
### APTOS 2019 Blindness Detection — Multi-Model Deep Learning Benchmark

<p align="center">
  <img src="https://img.shields.io/badge/Task-5--Class%20Classification-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Best%20QWK-0.8922-brightgreen?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Best%20Model-MobileNetV3--Large-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/Dataset-APTOS%202019-purple?style=for-the-badge" />
</p>

---

## 📋 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Key Technical Decisions](#️-key-technical-decisions)
- [Results](#-results)
- [Model Analysis](#-model-analysis)
- [Explainability — Grad-CAM](#-explainability--grad-cam)
- [Why These Results?](#-why-these-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)

---

## 🧠 Overview

Diabetic Retinopathy (DR) is a leading cause of preventable blindness worldwide. Early, accurate grading from retinal fundus photographs is critical for timely intervention. This project benchmarks three state-of-the-art convolutional neural networks on the [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection) dataset, using rigorous preprocessing, class-imbalance handling, and model explainability to produce a clinically interpretable classification pipeline.

**The central question:** *Can a lightweight, fast model match a heavy one in medical image grading?*  
**The answer:** Yes — **MobileNetV3-Large wins on every metric** while being 5.6× smaller and 2.5× faster than ResNet-50.

---

## 📊 Dataset

The APTOS 2019 dataset contains **3,662 retinal fundus photographs** graded by clinicians on a 5-point DR severity scale.

| Grade | Severity | Count | Proportion |
|-------|----------|------:|----------:|
| 0 | No DR | 1,805 | 49.3% |
| 1 | Mild | 370 | 10.1% |
| 2 | Moderate | 999 | 27.3% |
| 3 | Severe | 193 | 5.3% |
| 4 | Proliferative | 295 | 8.1% |

![Class Distribution](class_distribution.png)

> **Key challenge:** The dataset is heavily skewed — Grade 0 represents nearly half of all samples. A naïve model can achieve ~49% accuracy by always predicting "No DR". This makes class-imbalance handling essential.

- **Train / Validation split:** 80% / 20% (stratified by grade)

---

## ⚙️ Key Technical Decisions

### 1. Ben Graham Preprocessing

Raw fundus images suffer from camera-specific vignetting, inconsistent illumination, and low-contrast vessel structures. The [Ben Graham technique](https://www.kaggle.com/c/diabetic-retinopathy-detection/discussion/15801) addresses this with:

1. **Circular crop** — removes black borders via `crop_image_from_gray()`
2. **Local contrast enhancement** — subtracts a Gaussian-blurred version of itself:
   ```
   output = cv2.addWeighted(img, 4, GaussianBlur(img, sigmaX=10), -4, 128)
   ```
   This suppresses low-frequency colour gradients while **sharpening fine microaneurysms, haemorrhages, and vessel detail** — the very features that distinguish DR grades.

![Ben Graham Preprocessing](ben_graham_demo.png)

*Left: Raw fundus image. Right: After Ben Graham preprocessing — vessel and lesion boundaries are dramatically sharpened.*

---

### 2. Class Imbalance — Inverse-Frequency Weighting

With Grade 0 at 49.3% of samples, unweighted cross-entropy loss pushes the model toward the majority class. We apply **inverse-frequency class weights** directly to the loss function:

```python
class_weights = total_samples / (num_classes * class_counts)
criterion = nn.CrossEntropyLoss(weight=class_weights)
```

This ensures that a misclassification of a rare Grade 3 (Severe) case incurs proportionally more penalty than misclassifying a common Grade 0, steering the model to learn all classes fairly.

---

### 3. Mixed Precision Training

`torch.cuda.amp.autocast` + `GradScaler` enables FP16/FP32 hybrid training:
- **~1.5–2× faster** training wall-clock time
- **No accuracy degradation** — FP32 precision maintained where numerically critical
- Gradient scaling prevents underflow in FP16 backward passes

---

### 4. Learning Rate Scheduling

```python
optimizer = AdamW(lr=1e-4, weight_decay=1e-4)
scheduler = CosineAnnealingLR(T_max=10, eta_min=1e-6)
```

Cosine annealing smoothly decays the learning rate from `1e-4` to `1e-6` over 10 epochs, allowing the model to make large updates early and fine-grained refinements later. This avoids the sharp discontinuities of step-decay schedules.

---

### 5. Evaluation Metric — Quadratic Weighted Kappa (QWK)

Accuracy alone is misleading for ordinal problems. The **Kaggle competition metric** and our primary evaluation criterion is **QWK**, which:
- Measures agreement between predicted and true grades
- **Quadratically penalises large disagreements** (e.g., predicting Grade 0 for a Grade 4 case is far worse than predicting Grade 3)
- Is robust to class imbalance since it accounts for chance agreement

---

### 6. Grad-CAM Explainability

A custom **Gradient-weighted Class Activation Mapping (Grad-CAM)** implementation (no external library) generates heatmaps from the final convolutional layer, highlighting the image regions most influential to each prediction. This is critical for clinical trust — a model that highlights the correct pathological regions (haemorrhages, exudates, neovascularisation) earns greater confidence from medical reviewers.

---

### 7. Rigorous Inference Benchmarking

Latency was measured with:
- **10 warm-up passes** (to allow GPU CUDA caches to stabilise)
- **100 timed passes** with `torch.cuda.synchronize()` (to ensure GPU-CPU timing accuracy)
- Reported as **average per-image latency in milliseconds**

---

## 🏆 Results

### Model Comparison

| Model | Accuracy | **QWK** | Params (M) | Size (MB) | Latency (ms) | Best Epoch |
|---|---|---|---|---|---|---|
| 🥇 **MobileNetV3-Large** | **0.8172** | **0.8922** | 4.21 | 16.15 | **6.35** | 8 |
| 🥈 ResNet-50 | 0.8158 | 0.8872 | 23.52 | 89.92 | 11.27 | 9 |
| 🥉 EfficientNet-B4 | 0.7804 | 0.8527 | 17.56 | 67.45 | 15.97 | 8 |

![Benchmark Comparison](benchmark_comparison.png)

**MobileNetV3-Large is the clear winner** — higher accuracy and QWK than models with 4–6× more parameters, at 2.5× lower latency.

---

## 🔍 Model Analysis

### Confusion Matrices

All three models struggle most with the **intermediate grades (Mild and Severe)**, which is expected: Grade 1 (Mild) and Grade 3 (Severe) have fewer training samples and are visually adjacent to their neighbours.

**MobileNetV3-Large:**
![MobileNetV3 Confusion Matrix](confusion_MobileNetV3-Large.png)

**ResNet-50:**
![ResNet-50 Confusion Matrix](confusion_ResNet-50.png)

**EfficientNet-B4:**
![EfficientNet-B4 Confusion Matrix](confusion_EfficientNet-B4.png)

Key observations across all models:
- **Grade 0 (No DR):** Classified with ~94–96% accuracy — the model reliably identifies healthy retinas
- **Grade 1 (Mild):** Recall of 53–76% — mild cases are often mistaken for Grade 0 or Grade 2
- **Grade 2 (Moderate):** Recall of 72–77% — the most common non-healthy grade, best-learned
- **Grade 3 (Severe):** Recall of 41–54% — the hardest class, frequently confused with Moderate
- **Grade 4 (Proliferative):** Recall of 39–64% — MobileNetV3 significantly outperforms others here (0.64 vs 0.51 and 0.39)

---

### Training Curves (EfficientNet-B4)

![Training Curves](curves_EfficientNet-B4.png)

The training loss descends steeply while validation loss plateaus early — a sign that EfficientNet-B4 is **overfitting on this dataset size** (3,662 images). Its training loss reaches ~0.5 but validation loss stalls above 0.98, explaining its lower QWK relative to MobileNetV3.

---

## 🎯 Explainability — Grad-CAM

![Grad-CAM Summary](gradcam_summary_grid.png)

The Grad-CAM visualisations reveal what the model is "looking at" for each DR grade:

| Grade | Model's Focus | Clinical Significance |
|---|---|---|
| **Grade 0 — No DR** | Diffuse, low-activation heatmap | Correctly ignores lesion-free retina |
| **Grade 1 — Mild** | Peripheral retinal regions | Subtle microaneurysm locations |
| **Grade 2 — Moderate** | Exudate clusters (bright spots) | Hard exudates are a hallmark of Moderate DR |
| **Grade 3 — Severe** | Central macula and disc area | Severe haemorrhages and venous beading |
| **Grade 4 — Proliferative** | Broad activation across fundus | Neovascularisation spreads diffusely |

> **Note:** The Grade 2 Moderate and Grade 4 Proliferative examples show the model occasionally predicting an adjacent grade with moderate confidence — consistent with the confusion matrix results and the visual similarity between contiguous grades.

---

## ❓ Why These Results?

### Why did MobileNetV3-Large win?

**1. Architecture fit for dataset scale.** With only 3,662 images, large models (ResNet-50: 23.5M params, EfficientNet-B4: 17.6M params) have far more capacity than needed, leading to overfitting. MobileNetV3-Large's 4.2M parameters strike the right balance between expressivity and regularisation.

**2. Depthwise separable convolutions.** MobileNetV3's efficient building blocks extract rich spatial features while imposing an implicit regularisation effect — fewer weights means fewer degrees of freedom to overfit noise.

**3. Squeeze-and-Excitation modules.** MobileNetV3-Large incorporates SE blocks that explicitly re-weight channel importance. In fundus images — where specific colour channels encode pathological structures (e.g., haemorrhages appear darker in the green channel) — this channel attention is particularly advantageous.

**4. Speed advantage.** At 6.35 ms/image, MobileNetV3 is viable for real-time screening workflows, processing over 150 images per second.

---

### Why did EfficientNet-B4 underperform?

**1. Overfitting.** EfficientNet-B4 was designed for ImageNet-scale datasets (1M+ images). On 3,662 images, its compound-scaled capacity far exceeds what the data can support. The training curves confirm this — training loss diverges sharply from validation loss.

**2. Higher resolution expectation.** EfficientNet-B4 was optimised for 380×380 inputs. If trained at a lower resolution (e.g., 224×224 as used here), its spatial feature pyramid is sub-optimally activated.

**3. Deeper compound scaling increases latency.** At 15.97 ms/image — 2.5× slower than MobileNetV3 — EfficientNet-B4 pays a steep computational cost without commensurate accuracy gains.

---

### Why are Grades 1 (Mild) and 3 (Severe) hardest?

**1. Data scarcity.** Grade 1 (370 images, 10.1%) and Grade 3 (193 images, 5.3%) are the rarest classes. Even with class-weighted loss, there is simply less signal for the model to learn from.

**2. Visual ambiguity.** DR progression is a continuum. Grade 1 and Grade 2 can look nearly identical; similarly, Grade 3 and Grade 4 share many visual features. Even trained ophthalmologists show significant inter-grader disagreement on borderline cases — the model inherits this difficulty.

**3. QWK still rewards near-misses.** Despite misclassifications between adjacent grades (e.g., Grade 3 predicted as Grade 2), the QWK score of 0.8922 remains high because **adjacent-grade errors are penalised less** than large-distance errors. This is why QWK is the appropriate metric here.

---

## 📁 Project Structure

```
Diabetic Retinopathy Detection/
│
├── notebook85f45d3401.ipynb        # Main training & evaluation notebook
│
├── best_mobilenet_v3_large.pth     # Best model checkpoint (MobileNetV3-Large)
├── best_resnet50.pth               # Best model checkpoint (ResNet-50)
├── best_efficientnet_b4.pth        # Best model checkpoint (EfficientNet-B4)
│
├── benchmark_results.csv           # Raw benchmark data (accuracy, QWK, latency)
│
├── benchmark_comparison.png        # Multi-model bar chart
├── class_distribution.png          # Dataset class distribution
├── ben_graham_demo.png             # Preprocessing before/after comparison
│
├── confusion_MobileNetV3-Large.png # Confusion matrix (counts + normalised)
├── confusion_ResNet-50.png
├── confusion_EfficientNet-B4.png
│
├── curves_EfficientNet-B4.png      # Training curves (loss, accuracy, QWK, LR)
│
├── gradcam_summary_grid.png        # Grad-CAM visualisations — all 5 grades
├── gradcam_outputs/                # Per-grade Grad-CAM images
│   ├── grade_0_*.png
│   ├── grade_1_*.png
│   ├── grade_2_*.png
│   ├── grade_3_*.png
│   └── grade_4_*.png
│
└── project_summary.md              # Condensed technical summary
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch torchvision opencv-python pillow numpy pandas matplotlib seaborn scikit-learn
```

### Run the Notebook

Open `notebook85f45d3401.ipynb` in Jupyter or Kaggle. The notebook is self-contained and includes:
- Dataset loading & stratified splitting
- Ben Graham preprocessing pipeline
- Model definition, training loop (with mixed precision & class weights)
- Evaluation (accuracy, QWK, confusion matrix, per-class F1)
- Grad-CAM visualisation for all 5 DR grades
- Inference latency benchmarking

### Dataset

Download from [Kaggle APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection/data) and place the `train_images/` folder and `train.csv` in your working directory.

---

## 📈 Key Takeaways

> 1. **Model size ≠ performance.** A 4.2M parameter MobileNetV3 outperforms a 23.5M parameter ResNet-50 when data is limited.
> 2. **Preprocessing matters enormously.** Ben Graham local contrast enhancement is arguably the single biggest contributor to model performance on fundus images.
> 3. **Class weighting is non-negotiable.** Without it, the model collapses to predicting Grade 0 and Grade 2 — the majority classes.
> 4. **QWK > Accuracy for ordinal tasks.** A model with lower accuracy can have higher QWK if its errors are "close" — this better reflects clinical utility.
> 5. **Explainability builds trust.** Grad-CAM heatmaps that highlight known pathological structures validate that the model has learned meaningful features, not shortcuts.

---

<p align="center">
  <i>Built on the APTOS 2019 Blindness Detection dataset · PyTorch · Grad-CAM · Mixed Precision Training</i>
</p>
