# Baseline experiment record

This record transcribes the completed Google Colab run and evaluation output supplied by the project team. The training run and evaluation artifacts are stored in Google Drive at `/content/drive/MyDrive/pothole_project/results/`. The run date was not present in the captured log.

## Experiment setup

| Setting | Recorded value |
|---|---|
| Detector | Standard Ultralytics YOLOv8n, initialized from pretrained `yolov8n.pt` |
| Training data | Clear-weather subset only |
| Clear split | 736 train / 158 validation / 158 test images; image-level 70/15/15 split, seed 42 |
| Classes | Pothole; manhole cover |
| Epochs / batch / image size | 100 / 16 / 640 px |
| Optimizer / initial learning rate | AdamW / 0.01 |
| Runtime | Tesla T4, 14,913 MiB reported; Python 3.13.18; PyTorch 2.14.1+cu130; Ultralytics 8.4.239 |
| Training time | 0.635 hours (about 38 minutes) |

The baseline trained for 100 epochs. Ultralytics reported 736 clear training images and 158 clear validation images. The best and last checkpoints were saved under `pothole_project/results/yolov8_baseline/weights/` in Drive.

## Best checkpoint validation

The final validation printed for `best.pt` reports 158 images and 321 objects:

| Precision | Recall | mAP50 | mAP50–95 |
|---:|---:|---:|---:|
| 0.756 | 0.546 | 0.650 | 0.302 |

## Held-out clear test and adverse-condition tests

The same clear-trained checkpoint was evaluated on the held-out clear test split and then separately on every adverse-condition folder. Values below are the overall class-averaged results copied from the Colab outputs. More decimal places are available in the JSON files saved by the notebook.

| Test split | Images | Objects | Precision | Recall | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| Clear | 158 | 352 | 0.741 | 0.552 | 0.605 | 0.268 |
| Rain | 286 | 475 | 0.407 | 0.309 | 0.282 | 0.113 |
| Sunset | 201 | 404 | 0.502 | 0.320 | 0.260 | 0.088 |
| Evening | 250 | 339 | 0.599 | 0.343 | 0.369 | 0.140 |
| Night | 310 | 262 | 0.472 | 0.258 | 0.237 | 0.062 |

Per-class results from the captured test outputs:

| Split | Class | Images | Objects | Precision | Recall | mAP50 | mAP50–95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Clear | Pothole | 125 | 311 | 0.732 | 0.519 | 0.590 | 0.219 |
| Clear | Manhole cover | 25 | 41 | 0.750 | 0.585 | 0.620 | 0.317 |
| Rain | Pothole | 185 | 400 | 0.263 | 0.378 | 0.265 | 0.093 |
| Rain | Manhole cover | 41 | 75 | 0.551 | 0.240 | 0.299 | 0.133 |
| Sunset | Pothole | 156 | 364 | 0.350 | 0.366 | 0.263 | 0.067 |
| Sunset | Manhole cover | 24 | 40 | 0.654 | 0.275 | 0.257 | 0.110 |
| Evening | Pothole | 164 | 286 | 0.588 | 0.509 | 0.494 | 0.172 |
| Evening | Manhole cover | 39 | 53 | 0.610 | 0.177 | 0.244 | 0.107 |
| Night | Pothole | 144 | 220 | 0.409 | 0.255 | 0.206 | 0.048 |
| Night | Manhole cover | 33 | 42 | 0.535 | 0.262 | 0.269 | 0.076 |

The adverse-condition mAP50 values are lower than the clear test value in this run. This indicates a cross-condition performance gap for this clear-trained baseline; it does not establish why the gap occurs or prove that a particular modification would close it.

## Comparison with the cited paper

The 2024 paper reports mAP@0.5 = 0.867 and mAP@[0.5:0.95] = 0.391 for its proposed modified YOLOv8 on its clear subset. Those are the authors' published results, not results from this project. This project currently reports 0.605 and 0.268 on its clear test split using standard YOLOv8n. These numbers are not an apples-to-apples comparison: the model size and architecture, training setup, software, image size, data split, and hardware differ. The paper uses YOLOv8l/RT-DETR-l experiments, MUNIT-generated weather data, and its own YOLO modifications; this baseline uses none of those methods. See the [original paper](https://doi.org/10.1007/s11042-024-19723-6).

The supplied Rain labels contain 400 pothole boxes, while the paper's dataset table reports 383; the 75 manhole boxes match. The local annotations were preserved as supplied and must not be edited to force agreement.

## Clear filename-prefix-disjoint YOLOv8n experiment

This is a separate training run from the image-random baseline above. It trains a new pretrained YOLOv8n checkpoint on the generated `clear_video_disjoint.yaml`; it does not reuse the random-split checkpoint. The run was completed in Google Colab and the saved artifacts are under `/content/drive/MyDrive/pothole_project/results/yolov8n_video_disjoint/`. Based on the source dataset's filename convention, the groups are distinct directional video clips, but the validation and test clips belong to the same collection-day ID.

| Setting | Recorded value |
|---|---|
| Detector and initialization | Standard Ultralytics YOLOv8n, pretrained `yolov8n.pt` |
| Split | Filename-prefix-disjoint candidate split; train 667 / validation 193 / test 192 Clear images |
| Class boxes | Train 1,353 potholes / 152 manhole covers; validation 264 / 41; test 279 / 39 |
| Training configuration | 100 epochs requested, early stopping at epoch 72, best checkpoint at epoch 42; batch 16; image size 640; AdamW; lr0 0.01; seed 42; patience 30 |
| Runtime | Tesla T4, 14,913 MiB reported; Python 3.13.18; PyTorch 2.14.1+cu130; Ultralytics 8.4.242 |
| Training duration | 0.435 hours (about 26 minutes) |
| Artifacts | `weights/best.pt`, `weights/last.pt`, Ultralytics `results.csv`, plots, `args.yaml`, and project run configuration in the run directory |

### Validation and held-out Clear test

The best checkpoint's validation output is reported separately from the held-out test result. The held-out test set was evaluated after training using `split='test'` from the same YAML.

| Split | Images | Objects | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Clear validation, best checkpoint | 193 | 305 | 0.289 | 0.279 | 0.253 | 0.099 |
| Clear filename-prefix-disjoint test | 192 | 318 | 0.476 | 0.361 | 0.364 | 0.135 |

Per-class test metrics:

| Class | Images | Objects | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Pothole | 151 | 279 | 0.579 | 0.441 | 0.488 | 0.145 |
| Manhole cover | 26 | 39 | 0.373 | 0.282 | 0.240 | 0.124 |

The test evaluation outputs, including `predictions.json`, confusion matrix, and PR plots, are in `results/yolov8n_video_disjoint/evaluations/clear_video_test/`. Ultralytics warned that Drive image reads were slow; this affected loading speed, not the reported metric values. The run used Ultralytics 8.4.242, three patch versions newer than the original image-random baseline's 8.4.239; record that software difference when interpreting the two runs.

## Limits and reporting notes

- The original Clear baseline uses a random image-level split, so adjacent frames can cross partitions. The follow-up assigns train = `Vid_1_Ca`, `Vid_1_Pr`, `Vid_2_Ca`, `Vid_2_Pr`; validation = `Vid_3_Ca`; and test = `Vid_3_Pr`. No exact directional video prefix crosses splits. The dataset paper defines `Vid_3` as a day ID and `Ca`/`Pr` as opposite driving directions; it says the data were collected along the same road segment on different dates. The visible timestamps in the first local `Vid_3` frames are both 2022-07-07 and are about 66 seconds apart. Therefore, validation and test are separate directional clips, but share a collection day and road context. Describe the protocol as clip-level video-disjoint, not day/session/location-disjoint. Validation and test are not fully independent at the day/session level.
- The image-random and filename-prefix-disjoint YOLOv8n experiments each use one seed and one run. The results do not include repeated-seed variation or confidence intervals.
- The weather folders were evaluated as test sets; the detector was trained only on clear-weather images. Weather condition is folder metadata, not a model prediction.
- This experiment does not implement MUNIT, YOLOv8l, RT-DETR-l, DWConv changes, ADASPP, GAM, CST, or an extra small-object head.
- The per-condition plots and confusion matrices are in the corresponding Drive evaluation folders: `test_evaluation`, `eval_rain`, `eval_sunset`, `eval_evening`, and `eval_night`.
- Prediction images are now generated for all five conditions: the 158-image held-out Clear test list and the full Rain, Sunset, Evening, and Night folders. They are saved under `pothole_project/predictions/{clear,rain,sunset,evening,night}` in Drive. The Night log showed no detections for its final seven images. A screenshot of adjacent Night frames shows several pothole boxes with confidence scores from 0.28 to 0.62 and at least one frame without a box. For `Vid_Pr_night_00000101.jpg`, the single pothole prediction had confidence 0.336 and same-class IoU 0.559 against its label, so it is a true positive at IoU 0.50 for that example. For `Vid_Ca_night_00000145.jpg`, the source label contains one class-0 pothole while the prediction image has no box, so this is a false negative example. A Rain screenshot shows predictions for both potholes and manhole covers, but those displayed boxes have not yet been checked against their labels. These sample checks do not replace the aggregate metrics. Adjacent video frames are not independent examples.

These measurements are useful baseline evidence for the college project. A research paper should describe the cross-condition gap and the evaluation limits honestly, and should avoid claiming a full reproduction of the cited method.

## Filename-prefix-disjoint YOLOv8n: adverse-condition evaluation

The same YOLOv8n checkpoint trained on the Clear filename-prefix split was evaluated on the complete Rain, Sunset, Evening, and Night folders using the generated condition-specific YAML files. These are condition-folder evaluations and may contain temporally related frames; they are not sequence-independent adverse-weather test sets. Evaluation ran on a Tesla T4 with Ultralytics 8.4.242. The console reported slow Google Drive reads, which affected throughput, not the computed metrics.

| Condition folder | Images | Objects | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Rain | 286 | 475 | 0.391 | 0.225 | 0.236 | 0.097 |
| Sunset | 201 | 404 | 0.347 | 0.322 | 0.220 | 0.072 |
| Evening | 250 | 339 | 0.576 | 0.364 | 0.414 | 0.180 |
| Night | 310 | 262 | 0.348 | 0.218 | 0.221 | 0.076 |

The run reported metrics and saved plots and COCO-format predictions under `pothole_project/results/yolov8n_video_disjoint/evaluations/{rain,sunset,evening,night}_video_test/`. Values are also recorded in `experimental_metrics.csv`. Do not combine these results with the earlier image-random checkpoint's weather results as if they were the same model or protocol.

Annotated prediction images were subsequently generated from this same checkpoint at confidence threshold 0.25 for all four condition folders. The run processed 286 Rain, 201 Sunset, 250 Evening, and 310 Night images. Outputs are saved in Drive under `pothole_project/predictions/yolov8n_video_disjoint/{rain,sunset,evening,night}/`. The prediction folders have not been exhaustively reviewed; only the selected examples below were manually checked. The evaluation metrics above remain the quantitative results.

### Manually reviewed examples from the prefix-split checkpoint

The review cell selected the first sorted image with a non-empty label and the first with an empty label in each condition folder. It ran inference at confidence threshold 0.25 and marked same-class detections matched only when IoU was at least 0.50. The first labeled example was missed in every condition:

| Condition | Labeled example | Ground-truth boxes | Predicted boxes | TP | FN | FP |
|---|---|---:|---:|---:|---:|---:|
| Rain | `Vid_Ca_rain_00000002.jpg` | 1 | 0 | 0 | 1 | 0 |
| Sunset | `Vid_Ca_sunset_00000000.jpg` | 1 | 0 | 0 | 1 | 0 |
| Evening | `Vid_Ca_evening_00000002.jpg` | 2 | 0 | 0 | 2 | 0 |
| Night | `Vid_Ca_night_00000035.jpg` | 1 | 0 | 0 | 1 | 0 |

The selected empty-label examples—`Vid_Ca_rain_00000000.jpg`, `Vid_Ca_sunset_00000002.jpg`, `Vid_Ca_evening_00000000.jpg`, and `Vid_Ca_night_00000000.jpg`—each had zero predictions. These filenames were selected by sorted order, not sampled randomly, so the visual review is illustrative and cannot estimate model performance. TP/FN/FP here are counts for individual images, not dataset-level metrics.

## Why the filename-prefix-disjoint experiment was added

The first Clear experiment split individual images randomly. The Clear set contains consecutive frames extracted from driving videos, so adjacent or near-adjacent views of the same road can land in both training and test partitions. The detector may then be evaluated on frames visually similar to training frames. This creates a risk of temporal leakage and can make an image-random test score optimistic for performance on a new clip.

The follow-up split assigns complete filename-prefix groups to a single partition. It was added to evaluate the same YOLOv8n baseline under a stricter clip holdout. The split utility selected whole groups while seeking image and class-count proportions near the requested 70/15/15 division. Whole clips prevent exact proportions: the realized split is 667 train images (63.40%), 193 validation images (18.35%), and 192 test images (18.25%).

| Partition | Clear directional clip prefixes | Images | Pothole boxes | Manhole-cover boxes |
|---|---|---:|---:|---:|
| Train | `Vid_1_Ca`, `Vid_1_Pr`, `Vid_2_Ca`, `Vid_2_Pr` | 667 | 1,353 | 152 |
| Validation | `Vid_3_Ca` | 193 | 264 | 41 |
| Test | `Vid_3_Pr` | 192 | 279 | 39 |

No exact directional filename prefix crosses partitions. The source dataset naming convention identifies `Vid_3` as a collection-day ID and `Ca`/`Pr` as opposite driving directions. The first local `Vid_3_Ca` and `Vid_3_Pr` timestamps are on 2022-07-07 and approximately 66 seconds apart. Therefore, this is a **filename-prefix clip-disjoint** split, not a day-, session-, or location-disjoint test. Validation and test share day and road context. The split manifest and YAML are in Drive under `pothole_project/data_splits/`; the model run and evaluation artifacts are under `pothole_project/results/yolov8n_video_disjoint/`.

## Direct comparison of the Clear test protocols

| Experiment | Clear train / val / test images | Clear test objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Image-random split | 736 / 158 / 158 | 352 | 0.741 | 0.552 | 0.605 | 0.268 |
| Filename-prefix clip-disjoint | 667 / 193 / 192 | 318 | 0.476 | 0.361 | 0.364 | 0.135 |
| Difference (clip-disjoint minus image-random) | - | - | -0.265 (-26.55 pp) | -0.191 (-19.08 pp) | -0.241 (-24.08 pp) | -0.133 (-13.34 pp) |

These are different test images and the training sets differ in size and membership; they are not paired evaluations of the same examples. The runs also used Ultralytics 8.4.239 and 8.4.242, respectively. The lower clip-disjoint Clear metrics are consistent with the image-random split having provided an easier or more correlated test, but the two runs do **not** isolate the split protocol as the sole cause. Do not describe this score difference as a causal estimate of leakage.

## Adverse-condition checkpoint comparison

Both checkpoints were evaluated on the same full condition folders. The image-random checkpoint was trained on the original random Clear split; the clip-disjoint checkpoint was trained on the prefix-disjoint Clear split. These adverse folders contain temporally related frames and are not clip-disjoint tests. Values below are mAP; the full precision/recall/mAP tables for each checkpoint are recorded above.

| Condition folder | Images / objects | Image-random mAP@0.5 / mAP@0.5:0.95 | Clip-disjoint mAP@0.5 / mAP@0.5:0.95 | Change in mAP@0.5 / mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Rain | 286 / 475 | 0.282 / 0.113 | 0.236 / 0.097 | -0.046 / -0.016 |
| Sunset | 201 / 404 | 0.260 / 0.088 | 0.220 / 0.072 | -0.041 / -0.017 |
| Evening | 250 / 339 | 0.369 / 0.140 | 0.414 / 0.180 | +0.045 / +0.041 |
| Night | 310 / 262 | 0.237 / 0.062 | 0.221 / 0.076 | -0.016 / +0.014 |

The changes are mixed: the clip-disjoint checkpoint is lower on Rain and Sunset mAP@0.5, higher on Evening, and slightly lower on Night; mAP@0.5:0.95 is lower on Rain/Sunset but higher on Evening/Night. These differences are descriptive because the checkpoints were trained on different Clear splits and different Ultralytics patch versions. Weather-folder frame correlation also limits interpretation.

## Research-paper-ready interpretation

> To reduce the risk that temporally adjacent video frames appeared in both training and testing, we added a filename-prefix clip-disjoint Clear split. Complete directional clips were assigned to train (667 images), validation (193), or test (192), with no exact clip prefix crossing partitions. A standard YOLOv8n model trained on this split achieved precision 0.476, recall 0.361, mAP@0.5 0.364, and mAP@0.5:0.95 0.135 on the Clear test partition. The earlier image-random run achieved 0.741, 0.552, 0.605, and 0.268, respectively, on its separate 158-image test partition. Because the test examples, training-set sizes, and Ultralytics patch versions differ, this score change is not a controlled estimate of the effect of splitting by clip. The split is clip-disjoint only: validation and test use opposite-direction `Vid_3` clips from the same collection day and road context. Accordingly, this provides a more cautious clip-level evaluation than the image-random split, but does not establish generalization to a new day or location.

For adverse-condition results, say explicitly that the same four condition folders were evaluated by both checkpoints, but these folders are not clip-held-out. The video-prefix checkpoint obtained mAP@0.5 of 0.236 (Rain), 0.220 (Sunset), 0.414 (Evening), and 0.221 (Night). Do not attribute the condition-wise differences solely to the split: training-set membership/size and Ultralytics patch version also changed.
