# APTOS 2019 Diabetic Retinopathy Detection

## Project Summary

### 📌 Dataset

- **Dataset**: APTOS 2019 Blindness Detection (Kaggle)
- **Total images**: 3,662 retinal fundus photographs
- **Number of classes**: 5 (Grade 0 – No DR → Grade 4 – Proliferative DR)
- **Train / Val split**: 80 / 20 (stratified)

### 🏆 Best Model

| Attribute                      | Value                 |
| ------------------------------ | --------------------- |
| Model                          | **MobileNetV3-Large** |
| Validation Accuracy            | **0.8172**            |
| Quadratic Weighted Kappa (QWK) | **0.8922**            |
| Parameters                     | 4.21 M                |
| Model Size                     | 16.15 MB              |
| Avg Inference Latency          | 6.35 ms               |

### 📊 Model Comparison

| Model             | Accuracy | QWK    | Params (M) | Size (MB) | Latency (ms) |
| ----------------- | -------- | ------ | ---------- | --------- | ------------ |
| MobileNetV3-Large | 0.8172   | 0.8922 | 4.21       | 16.15     | 6.35         |
| ResNet-50         | 0.8158   | 0.8872 | 23.52      | 89.92     | 11.27        |
| EfficientNet-B4   | 0.7804   | 0.8527 | 17.56      | 67.45     | 15.97        |

### ⚙️ Key Technical Decisions

**1. Ben Graham Preprocessing**

- Circular crop / black border removal via `crop_image_from_gray()`
- Local contrast enhancement: `cv2.addWeighted(img, 4, GaussianBlur, −4, 128)`
- Removes low-frequency vignetting; sharpens fine vessel detail
- Configurable via `CFG['ben_graham']` flag

**2. Class Imbalance Handling**

- Inverse-frequency class weights applied to CrossEntropyLoss
- Grade 0 (No DR) ≈ 49 % of data — prevents majority-class dominance

**3. Mixed Precision Training**

- `torch.cuda.amp.autocast` + `GradScaler` for FP16/FP32 hybrid
- ~1.5–2× faster training with no accuracy degradation
- Compatible with DataParallel & single GPU

**4. Learning Rate Scheduling**

- `AdamW(lr=1e-4, weight_decay=1e-4)`
- `CosineAnnealingLR(T_max=10, eta_min=1e-6)` — smooth LR annealing

**5. Evaluation Metrics**

- **QWK** (Quadratic Weighted Kappa) — official Kaggle competition metric
- Accuracy, Per-class Precision / Recall / F1, Confusion matrix

**6. Explainability**

- Custom Grad-CAM implementation (no external library)
- Visualisations for all 5 DR severity grades
- Saved to `gradcam_outputs/` for medical inspection

**7. Inference Benchmarking**

- 10 warm-up passes + 100 timed passes with `torch.cuda.synchronize()`
- Reports per-image average latency in milliseconds

---
