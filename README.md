# Pneumonia Detection from Chest X-Rays using EfficientNet-B0

This project builds a convolutional neural network for detecting pneumonia from chest X-ray images, with attention to both predictive performance and practical reliability. Alongside standard classification metrics, the model incorporates cost-sensitive learning to account for the higher cost of missed diagnoses compared to false alarms, probability calibration to better align confidence scores with actual outcomes, and selective prediction to flag low-confidence cases for further review rather than forcing a decision. Visual attention mapping is used to inspect what regions of an image the model relies on when making predictions.

The goal of this project is to explore how deep learning models for medical imaging can be evaluated more thoroughly than accuracy alone allows, and to apply some of the considerations relevant to real-world healthcare applications, such as handling uncertainty and asymmetric error costs. It is intended as a practical exercise in building and analyzing a classification system with attention to these factors, rather than a claim of clinical readiness.

## Results

### Classification Results
![Classification Results](image.png)

### Reliability Curve
![Reliability Curve](outputs/calibration_curve.png)

### ROC-AUC Curve
![ROC-AUC Curve](outputs/roc_curve.png)

### GRAD-CAM Captures
![GRAD-CAM Captures](outputs/gradcam_examples.png)
## Dataset

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) —
~5,800 pediatric chest X-rays, labeled NORMAL / PNEUMONIA, pre-split into train/val/test.


## Approach

- **Backbone**: EfficientNet-B0, ImageNet-pretrained, two-phase fine-tuning.

- **Class imbalance**: handled two ways — a class-balanced sampler during training, and a
  `pos_weight` in `BCEWithLogitsLoss` that further penalizes missed pneumonia cases
  (false negatives) beyond what class balance alone would do.

- **Calibration**: temperature scaling (a single learned scalar), fit on validation logits,
  applied to test-time predictions.

- **Selective prediction**: confidence = `max(p, 1-p)`; predictions below a chosen threshold
  are marked "abstain" rather than forced into a class.

- **Interpretability**: Grad-CAM heatmaps on the last convolutional block, to sanity-check
  that the model is attending to lung regions rather than spurious artifacts.


## To Run

```bash
pip install -r requirements.txt
python -m src.train             
python -m src.run_pipeline 
```


## Honest limitations

- Pediatric-only dataset (ages 1–5); not validated on adult chest X-rays.
- Single public dataset — no external validation set from a different hospital/scanner,
  which is the real test of generalization in medical imaging.
- Temperature scaling corrects calibration on the same distribution it's fit on; it does not
  fix miscalibration under distribution shift.
- Selective prediction reduces risk on *covered* cases but does not eliminate error — the
  risk-coverage table is a tradeoff, not a guarantee.
