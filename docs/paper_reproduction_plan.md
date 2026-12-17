# Paper reproduction plan

This plan records the target methodology from Jakubec et al. (2024) and maps it to experiments for this project. The repository has prior YOLOv8n runs and now includes MUNIT pilot code; the MUNIT model has not yet been trained on project images. Run status and evidence must be checked from Drive artifacts before manuscript claims are made.

## 1. Paper and data sources

Primary reference:

Jakubec, M., Lieskovská, E., Bučko, B., & Zábovská, K. (2024). *Pothole detection in adverse weather: leveraging synthetic images and attention-based object detection methods*. Multimedia Tools and Applications, 83, 86955–86982. <https://doi.org/10.1007/s11042-024-19723-6>

The object-detection dataset is attributed to Bučko et al. (2022), *Computer Vision Based Pothole Detection under Challenging Conditions*, Sensors 22(22), 8878. The 2024 paper's data availability statement links a Figshare record: <https://doi.org/10.6084/m9.figshare.21214400.v3>. Confirm the record files, annotation format, and reuse terms before preparing it.

The paper describes 2,099 images and two classes: `pothole` and `manhole cover`.

| Condition | Images | Instances | Potholes | Manhole covers |
|---|---:|---:|---:|---:|
| Clear | 1,052 | 2,128 | 1,896 | 232 |
| Rain | 286 | 458 | 383 | 75 |
| Sunset | 201 | 404 | 364 | 40 |
| Evening | 250 | 339 | 286 | 53 |
| Night | 310 | 262 | 220 | 42 |

The clear subset was divided 70/15/15 into train/validation/test. The real adverse-condition images were held for condition-specific evaluation. The reported generated data increased training/validation size by up to seven times. These are paper descriptions, not verified counts for any downloaded archive.

## 2. Reproduction targets

| ID | Experiment | Status | Notes |
|---|---|---|---|
| E0 | Standard YOLOv8 baseline | Existing code; unrun | Current notebook defaults to YOLOv8n, 640 px, 100 epochs, AdamW. This is a project smoke/baseline configuration, not the paper setup. |
| E1 | YOLOv8l on clear training data | Not implemented as a recorded experiment | Paper-scale comparison requires the paper's chosen pretrained weights and matched data protocol. |
| E2 | RT-DETR-l on clear training data | Not implemented as a recorded experiment | Ultralytics has an RT-DETR implementation; validate its exact version/configuration before comparing. |
| E3 | Modified YOLOv8l-P2 base | Missing | Four-scale P2/P3/P4/P5 head, including the additional small-object prediction head. |
| E4 | E3 + DWConv | Missing | Paper's first listed ablation addition. |
| E5 | E4 + ADASPP | Missing | Dense atrous paths and SimAM attention replace SPPF. |
| E6 | E5 + GAM | Missing | Global channel/spatial attention in the neck. |
| E7 | E6 + CST | Missing | Convolutional Swin Transformer blocks in the neck. |
| E8 | Detection models trained with accepted synthetic images | Implemented, not run | A compact MUNIT Rain pilot notebook, trainer, translator, provisional label mapping, and review-gated YOLO data builder are present. It uses local Clear/Rain clips, a 256 px/2,000-update pilot, and a 100-image translation review sample; this differs from the paper's BDD100K/300,000-iteration setup. |

Use a consistent seed, dataset split, image resolution, training schedule, and evaluation settings across comparable runs. Keep an experiment config and source/version record beside each run. Do not use adverse test images for training or tune on them.

## 3. Synthetic-data reproduction target

The paper trained MUNIT for unpaired image-to-image translation using BDD100K weather/time domains. It used 70,000 BDD100K training images and 10,000 validation images for translation domains, supplemented fog data from Roboflow sources, and used MUNIT with 300,000 iterations, batch size 4, and shortest-side resize 640 px. Translated clear pothole images were visually reviewed, and poor/invalid outputs were excluded. MUNIT models were trained separately by condition. The paper also describes locally collected rain/night examples and physically based rain rendering using disparity from Monodepth2.

Before claiming reproduction, archive the MUNIT source commit, configs, domain lists, trained checkpoint hashes, random seeds, output review rules, and image-to-label mapping. Confirm that translated images preserve object geometry before carrying the original boxes over. Synthetic images must stay in train/validation only; keep real weather test subsets separate.

### Project-specific MUNIT pilot currently implemented

`src/munit/` contains an educational PyTorch implementation of MUNIT's content/style factorization, AdaIN decoders, adversarial objectives, and image/content/style reconstruction. `notebooks/munit_weather_colab.ipynb` sets up a Rain pilot. The pilot translates only a sample of Clear training images using unpaired Rain `Vid_Ca` style images, holds Rain `Vid_Pr` for a matched baseline/augmented-detector evaluation, and requires human review of each generated image and provisional label before detector training. It is a methodological adaptation, not an exact reproduction of the paper's data scale or MUNIT settings. No MUNIT checkpoint, synthetic images, or augmented-detector metrics are included in the repository as completed experimental evidence.

## 4. Model architecture implementation target

The modified model is not a plug-in switch on standard YOLOv8. Implement and verify each component against the paper diagram/ablation sequence:

1. Start from YOLOv8-P2 and its P2/P3/P4/P5 detection scales.
2. Replace selected standard convolutions with DWConv and record where each substitution occurs.
3. Replace SPPF with ADASPP: dense atrous blocks, the paper's stated dilation rates, and SimAM attention.
4. Add GAM blocks at the documented neck locations.
5. Add CST/Swin-style blocks at the documented neck locations, respecting the paper's stated normalization modification.
6. Reduce detection-layer filters as described, and record the exact widths and layer indices.
7. Run the E3-E7 ablation sequence before training the final architecture.

The exact layer indices, filter widths, and YAML/module definitions must be recovered from the paper figures, equations, tables, or author code where available. Do not substitute a similarly named third-party block and call it an exact reproduction without comparing its implementation.

## 5. Paper-reported environment and training settings

The paper reports Ultralytics 8.0.138, PyTorch 1.11.0, CUDA 11.3, cuDNN 8, an RTX 3090 Ti with 24 GB VRAM, image size 1,088 px, SGD, initial learning rate 0.001, up to 500 epochs, and three warm-up epochs. MUNIT settings are listed separately above. Reproduce this stack in a separate container/environment if feasible; do not downgrade the current project environment blindly. If newer dependencies are used, call the work a methodological reimplementation rather than an exact software reproduction.

The current workstation cannot launch its Windows Store Python alias, and no NVIDIA driver utilities/GPU were detected in the workspace audit. Cloud GPU allocation must be checked by the user at runtime. No hardware availability is assumed in this plan.

## 6. Required evidence per completed run

Save these with each run:

- Run ID, source revision, experiment YAML/CLI command, package versions, GPU model/VRAM, and timestamp.
- Data source/version/license note, image and instance counts by split/class/condition, and split manifest.
- Best/last checkpoint, training results CSV/log, actual precision/recall/mAP50/mAP50-95, and evaluation split.
- Confusion matrix, PR curves, training curves, representative predictions, and failure cases.
- For synthetic runs: MUNIT config/checkpoint, generated-image manifest, human review decisions, and evidence that test images were excluded.
- For architecture runs: model graph/YAML, parameter count, FLOPs, latency measurement method, and ablation result.

## 7. Comparison rules

The paper reports up to 1,088 px detection input, distinct weather subsets, and a modified YOLOv8 result. A project result may be compared descriptively if datasets or runtimes differ, but label it as a different experiment. Do not place paper-reported values in project metric files or call them our results. Keep any paper comparison table in a separate row/column explicitly marked `published result`.

## References

- Jakubec et al. (2024): <https://doi.org/10.1007/s11042-024-19723-6>
- Bučko et al. (2022): <https://doi.org/10.3390/s22228878>
- Paper-linked data record: <https://doi.org/10.6084/m9.figshare.21214400.v3>
