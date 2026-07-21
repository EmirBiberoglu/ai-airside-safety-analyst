# External FOD Evaluation

## Status

This is an external-data prototype evaluation, not a production certification.

## Dataset

- Source: Roboflow Universe — FOD Runway Dataset
- License: CC BY 4.0
- Evaluation subset: 50 FOD-positive images
- Negative subset: 50 pavement crops selected outside annotated FOD bounding boxes
- Model: `fod_yolo11n_fod_a_v1.pt`

The negative samples are derived background crops rather than independently captured clean-airfield scenes. Results must therefore not be interpreted as real-world operational performance.

## Results

| Confidence | TP | FP | FN | TN | Precision | Recall | Specificity | False Alarm Rate | Accuracy |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 45 | 3 | 5 | 47 | 0.938 | 0.900 | 0.940 | 0.060 | 0.920 |
| 0.40 | 43 | 2 | 7 | 48 | 0.956 | 0.860 | 0.960 | 0.040 | 0.910 |
| 0.50 | 42 | 2 | 8 | 48 | 0.955 | 0.840 | 0.960 | 0.040 | 0.900 |

## Recommended Prototype Policy

- Confidence below 0.25: no detector-backed FOD finding.
- Confidence from 0.25 to 0.39: review-required evidence.
- Confidence at or above 0.40: strong detector-backed evidence.
- Operational decisions still require human verification.

The 0.50 threshold is not recommended because it increases false negatives without reducing false positives compared with 0.40.

## Remaining Limitations

- No independently captured clean-airfield dataset was available.
- Potential source-domain similarity and duplicate leakage have not been fully excluded.
- Performance may change under different cameras, weather, lighting, distance, resolution, and pavement conditions.
- PatchCore remains a non-production prototype and does not independently affect operational risk.
- This software is a research and demonstration system, not certified aviation safety equipment.
