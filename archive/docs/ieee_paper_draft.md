# IEEE-Style Paper Draft

> **Working draft — not ready for submission.** This draft records the completed YOLOv8n baseline and the actual metrics supplied from the Colab run. It does not claim reproduction of the 2024 paper's methods. Replace the figure placeholders with exported project artifacts, complete the open checks in Section IX, and have all team members verify the facts and writing before using an IEEE template. Do not submit this Markdown file as an IEEE-formatted manuscript without transferring it to the target conference/journal template.

## An End-to-End YOLOv8n Baseline for Pothole Detection Across Weather Conditions

**Author One**, **Author Two**, **Author Three**, and **Author Four**  
Department of **[department]**, **[college/university]**, **[city, country]**  
**[corresponding author email]**

### Abstract

Pothole detection from vehicle-mounted cameras is affected by illumination and weather changes. This paper documents an end-to-end YOLOv8n workflow using a research dataset with YOLO-format pothole and manhole-cover annotations. The workflow audits annotations, creates reproducible splits, fine-tunes pretrained weights on clear-weather images, evaluates clear and adverse-condition data, and stores checkpoints and outputs in Google Drive. On the 158-image random image-level Clear test split, YOLOv8n achieved precision 0.741, recall 0.552, mAP@0.5 0.605, and mAP@0.5:0.95 0.268. A separate clip-level video-disjoint run trained on 667 Clear images and tested on 192 held-out images achieved precision 0.476, recall 0.361, mAP@0.5 0.364, and mAP@0.5:0.95 0.135. The source dataset identifies `Vid_3_Ca` and `Vid_3_Pr` as opposite-direction video clips from the same day ID; thus clips are separated, but validation and test are not day/session-independent. The work does not claim weather classification or implementation of custom architecture modules.

**Index Terms—** pothole detection, adverse weather, object detection, YOLOv8, domain shift, road damage.

## I. Introduction

Road potholes can damage vehicles and create safety hazards. Camera-based object detection is attractive because it can use ordinary image sensors, but rain, low illumination, reflections, and other visibility changes can make road defects harder to recognize. Prior work has examined pothole detection under challenging conditions and introduced a dataset containing potholes and manhole covers [1]. Related research has also studied pothole detection across adverse weather and lighting conditions [2].

This project builds a workflow around a standard object detector: dataset validation, reproducible splitting, GPU training, checkpoint recovery, condition-specific evaluation, and visual error inspection. It asks: **How does a Clear-trained YOLOv8n perform across the supplied weather/lighting folders, and how do its recorded metrics differ between an image-random split and a filename-prefix clip-disjoint split?** The latter comparison is descriptive because the Clear test examples differ between protocols.

The completed work comprises: 1) a dataset audit and YOLO split-generation utility; 2) a Colab GPU workflow for pretrained YOLOv8n training and checkpointing; 3) image-level clear and condition-folder evaluation; and 4) a second YOLOv8n run with train/validation/test image lists separated by directional video clip. The clip prefixes do not cross partitions, but validation and test share collection-day ID 3 and the same road context. The experiments are baseline measurements and do not establish general robustness.

## II. Related Work

Bučko *et al.* presented a pothole dataset captured under different challenging weather and lighting conditions and evaluated object detectors [1]. The dataset includes both potholes and manhole covers, which can have visually similar appearances. Jakubec *et al.* studied pothole detection under adverse weather and lighting conditions [2]. This prior work motivates evaluating a Clear-trained detector on separate weather and lighting subsets.

The task and weather-organized data are related to [1] and [2]. The results in this manuscript come from the project team's standard YOLOv8n experiments described below.

## III. Dataset and Annotation Audit

The project received a directory named `Potholes_dataset` containing five condition folders. A read-only audit found 2,099 JPEG images and 2,099 adjacent TXT annotation files. Each non-empty annotation row contains five values: integer class ID, normalized box center-x, center-y, width, and height. Class 0 denotes pothole and class 1 denotes manhole cover. Coordinates were checked for finite normalized values in [0,1], class IDs were checked against the two-class definition, and each box was checked for positive width and height. Blank annotation files were counted as valid background images. The audit found 589 empty labels and no malformed rows in the inventory described in the project log. The image and label source files were not moved or rewritten.

### TABLE I — LOCAL DATASET COUNTS

| Condition | Images | Empty labels | Pothole boxes | Manhole-cover boxes | Total boxes |
|---|---:|---:|---:|---:|---:|
| Clear | 1,052 | 216 | 1,896 | 232 | 2,128 |
| Rain | 286 | 94 | 400 | 75 | 475 |
| Sunset | 201 | 45 | 364 | 40 | 404 |
| Evening | 250 | 80 | 286 | 53 | 339 |
| Night | 310 | 154 | 220 | 42 | 262 |
| **Total** | **2,099** | **589** | **3,166** | **442** | **3,608** |

The local Rain annotations contain 400 pothole boxes (475 total objects). This is 17 pothole boxes above the Rain count in the referenced dataset description [2]. The source archive version and reason for the count difference have not been verified; local labels were preserved and used as supplied. The source archive's reuse/license terms also require verification before redistribution or submission.

The dataset preparation utility locates condition folders by known aliases, checks matching labels, parses annotation rows, counts empty labels/objects/video prefixes, and writes absolute image-list files, YOLO YAML configuration files, and a JSON split manifest. It leaves the source files unchanged. The baseline used a seeded (`42`) image-level 70/15/15 split of the 1,052 Clear images: 736 train, 158 validation, and 158 test. The condition-specific configurations point to all images in their respective adverse folders. No adverse images were used in training. The adverse folders consist of road-camera video frames; adjacent frames may be correlated and should not be interpreted as independent driving events.

**[Insert Fig. 1 here: dataset montage with one original image from each of Clear, Rain, Sunset, Evening, and Night. Use actual images from the dataset; label each panel and retain source attribution.]**

## IV. Methodology

### A. Data Preparation and Reproducible Configuration

Dataset preparation runs before model training. The folder validator expects one folder for each of Clear, Rain, Sunset, Evening, and Night, with an image and same-basename label file for every frame. The split helper validates YOLO rows, counts boxes per class, and writes source-image lists and YAML files to a separate output directory. The YAML files identify the two class names and paths for train, validation, and test. A JSON manifest records the seed, partition membership, image counts, class counts, and sequence-prefix assignments. Keeping these outputs separate from the original dataset makes the split reproducible without modifying source data.

The standard split shuffles the clear image list using seed 42, then assigns 736 images to training, 158 to validation, and 158 to testing. This image-level partition does not guarantee separation by recording sequence. The clip-level split assigns complete directional video clips to partitions, selecting the assignment closest to requested image and class-box proportions. It places `Vid_1_Ca`, `Vid_1_Pr`, `Vid_2_Ca`, and `Vid_2_Pr` in training; `Vid_3_Ca` in validation; and `Vid_3_Pr` in testing, with 667, 193, and 192 images, respectively. No exact clip prefix crosses partitions. The source dataset defines `day_ID` as the collection day and `Ca`/`Pr` as opposite driving directions [1]. The first local `Vid_3_Ca` and `Vid_3_Pr` frames show 2022-07-07 timestamps 66 seconds apart. These are distinct directional clips, but validation and test share day ID 3 and road context; this is not a day/session/location-disjoint protocol.

The clip split was added because random assignment of individual frames can place visually adjacent views from one recording sequence in both training and testing. Such temporal overlap risks an overly familiar test set. Assigning complete filename-prefix groups to partitions reduces that specific risk and measures transfer to a different directional clip. The split is clip-level only: `Vid_3_Ca` and `Vid_3_Pr` share collection day and road context, so the experiment does not test transfer to a new day, route, or location.

### B. Baseline Detector

The implementation loads the standard Ultralytics YOLOv8n detector from pretrained `yolov8n.pt` and fine-tunes it as a two-class object detector. The model predicts object class and bounding-box location; it has no weather-classification output. The architecture is unmodified YOLOv8n. The notebook used a 640-pixel image size, batch size 16, 100 epochs, AdamW optimizer, initial learning rate 0.01, and random seed 42. Ultralytics used its standard training data pipeline and reported automatic mixed precision enabled. No synthetic adverse-weather images were included in these runs. The training log showed 736 training images and 158 validation images.

### C. Training Environment and Checkpointing

Training ran in Google Colab using a Tesla T4 GPU with 14,913 MiB reported GPU memory. The captured environment reported Python 3.13.18, PyTorch 2.14.1+cu130, and Ultralytics 8.4.239. The measured run time was approximately 0.635 hours (about 38 minutes). The Colab runtime was temporary, so the output directory was placed on mounted Google Drive. The best-performing and last checkpoints were saved under `pothole_project/results/yolov8_baseline/weights/`; Ultralytics training curves, logs, and run metadata were also saved with the run. A later runtime reset removed in-memory packages but did not remove Drive files. The workflow checks for a saved checkpoint before deciding whether to train or resume.

### D. Evaluation

The saved best checkpoint was evaluated on the held-out Clear test list and separately on Rain, Sunset, Evening, and Night. Each run used the corresponding dataset YAML and Ultralytics evaluation implementation at 640-pixel image size. Precision, recall, mAP@0.5, and mAP@0.5:0.95 were transcribed from actual evaluation output and saved as JSON/CSV where available. Ultralytics also generated confusion-matrix and precision-recall plots in the evaluation directories. The test-set weather category is provided by folder/configuration; the detector itself does not predict weather. Evaluating whole adverse folders is a cross-condition test of one fixed clear-trained checkpoint, not four separately trained models.

### E. Prediction and Manual Error Review

Inference used the saved best checkpoint and wrote annotated images to Drive. The notebook used image size 640 and confidence threshold 0.25 for prediction galleries. Predictions were generated for the 158-image held-out Clear test list and for all images in the adverse folders, with separate output directories by condition. A small number of Night examples were inspected by comparing prediction boxes with YOLO ground-truth labels. This produced one manually verified true-positive example and one false-negative example described in Section V-C. These examples are illustrative and were not used to tune the model or estimate aggregate metrics.

### F. Project Code Organization

The repository separates the workflow into small utilities: `src/prepare_dataset.py` validates the folder layout and produces split lists, YAML files, and a manifest; `src/dataset.py` inspects a YOLO YAML, checks images and labels, summarizes optional user-provided weather metadata, and draws sample boxes; `src/train.py` exposes weights, resume checkpoint, epochs, batch size, image size, learning rate, optimizer, device, output run name, and seed as command-line options; `src/evaluate.py` runs validation and saves metrics, plots, and a per-run CSV record; and `src/predict.py` saves labeled prediction images with optional user-supplied weather grouping. The notebook provides the Colab-specific dependency installation, Drive mount, source setup, GPU check, dataset preparation, training, evaluation, and prediction sequence. The reported metrics in this manuscript are from actual Colab outputs recorded by the project team; the utilities describe the reusable project interface and should not be represented as independently executed for every reported step unless that execution is verified.

### G. Filename-Prefix-Disjoint YOLOv8n Run

A separate pretrained YOLOv8n model was trained with `clear_video_disjoint.yaml`; it did not reuse the image-random checkpoint. The run requested 100 epochs and stopped early at epoch 72 using patience 30; the best checkpoint was from epoch 42. Settings were batch 16, image size 640, AdamW, initial learning rate 0.01, and seed 42. The run used a Tesla T4 (14,913 MiB reported), Python 3.13.18, PyTorch 2.14.1+cu130, and Ultralytics 8.4.242; elapsed time was 0.435 hours. Training used 667 images and validation used 193 images. The held-out Clear test set contains 192 images and 318 objects. The split is clip-level video-disjoint: no directional video clip prefix crosses partitions. Validation `Vid_3_Ca` and test `Vid_3_Pr` are opposite-direction clips from collection day 3 and share the same road context, so the test does not establish day/session or route-level independence.

**[Insert Fig. 2 here: project pipeline diagram — folder audit → clear-weather split and YAML generation → YOLOv8n fine-tuning → best checkpoint → Clear test and separate Rain/Sunset/Evening/Night evaluations. Mark adverse images as evaluation-only.]**

**[Insert Fig. 3 here: baseline detector schematic. Show the unmodified YOLOv8n backbone, neck, and two-class detection head. Label it “conceptual diagram of standard YOLOv8n; not the 2024 paper's modified architecture.” Cite the Ultralytics model documentation or the exact model YAML used.]**

## V. Experimental Results

### A. Aggregate Metrics

### TABLE II — YOLOv8n RESULTS BY EVALUATION SPLIT

| Evaluation split | Images | Ground-truth objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Clear validation (best checkpoint) | 158 | 321 | 0.756 | 0.546 | 0.650 | 0.302 |
| Clear test | 158 | 352 | 0.741 | 0.552 | 0.605 | 0.268 |
| Rain | 286 | 475 | 0.407 | 0.309 | 0.282 | 0.113 |
| Sunset | 201 | 404 | 0.502 | 0.320 | 0.260 | 0.088 |
| Evening | 250 | 339 | 0.599 | 0.343 | 0.369 | 0.140 |
| Night | 310 | 262 | 0.472 | 0.258 | 0.237 | 0.062 |

The Clear test mAP@0.5 is 0.605. The adverse-folder mAP@0.5 values are lower in this run, ranging from 0.237 at Night to 0.369 in the Evening folder. Night also has the lowest mAP@0.5:0.95 (0.062). This pattern is consistent with a cross-condition performance gap for a model trained only on Clear images. This experiment does not establish the cause of that gap or show that synthetic data or an architectural change would improve it.

### Metric Definitions

For a predicted box (B_p) and annotated box (B_g), intersection over union is (mathrm{IoU}=|B_p\cap B_g|/|B_p\cup B_g|). A detection is matched when its class is correct and its overlap reaches the selected IoU threshold, under the evaluator's matching procedure. Precision is (TP/(TP+FP)), and recall is (TP/(TP+FN)), where TP, FP, and FN denote true positives, false positives, and false negatives. Average precision (AP) summarizes a class's precision-recall curve; mean AP averages AP across classes. mAP@0.5 uses IoU 0.50; mAP@0.5:0.95 averages over thresholds 0.50 through 0.95 in increments of 0.05. Reported values below are copied from the actual Ultralytics output, not manually estimated.

### B. Per-Class Results

### TABLE III — PER-CLASS PRECISION, RECALL, AND mAP

| Split | Class | Images containing class | Instances | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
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

### C. Filename-Prefix-Disjoint Clear Results

### TABLE IV — YOLOv8n FILENAME-PREFIX-DISJOINT METRICS

| Split | Images | Objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Clear validation, best checkpoint | 193 | 305 | 0.289 | 0.279 | 0.253 | 0.099 |
| Clear held-out test | 192 | 318 | 0.476 | 0.361 | 0.364 | 0.135 |

Per-class test metrics were pothole: precision 0.579, recall 0.441, mAP@0.5 0.488, and mAP@0.5:0.95 0.145 (279 instances); manhole cover: precision 0.373, recall 0.282, mAP@0.5 0.240, and mAP@0.5:0.95 0.124 (39 instances). The test outputs and plots are saved under `results/yolov8n_video_disjoint/evaluations/clear_video_test/` in Drive. The earlier image-random and this prefix split are different protocols and should be reported separately.

### D. Filename-Prefix-Disjoint Adverse-Condition Results

### TABLE V — YOLOv8n FILENAME-PREFIX-DISJOINT CONDITION-FOLDER EVALUATION

| Condition folder | Images | Objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Rain | 286 | 475 | 0.391 | 0.225 | 0.236 | 0.097 |
| Sunset | 201 | 404 | 0.347 | 0.322 | 0.220 | 0.072 |
| Evening | 250 | 339 | 0.576 | 0.364 | 0.414 | 0.180 |
| Night | 310 | 262 | 0.348 | 0.218 | 0.221 | 0.076 |

These evaluations use the same checkpoint as the Clear filename-prefix-disjoint test and the condition-specific generated YAMLs. They cover complete condition folders, so adjacent frames may be correlated; no sequence-independent adverse-weather claim is made. Plots, metrics, and COCO-format prediction records were saved under `results/yolov8n_video_disjoint/evaluations/{rain,sunset,evening,night}_video_test/`. The Drive read-speed warning affected throughput and did not interrupt evaluation.

### TABLE VI — SPLIT-PROTOCOL RESULTS ON CLEAR DATA

| Protocol | Evaluation partition | Images | Objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Image-random | Validation, best checkpoint | 158 | 321 | 0.756 | 0.546 | 0.650 | 0.302 |
| Image-random | Test | 158 | 352 | 0.741 | 0.552 | 0.605 | 0.268 |
| Filename-prefix clip-disjoint | Validation, best checkpoint | 193 | 305 | 0.289 | 0.279 | 0.253 | 0.099 |
| Filename-prefix clip-disjoint | Test | 192 | 318 | 0.476 | 0.361 | 0.364 | 0.135 |

On Clear test, the clip-disjoint run is lower than the image-random run by 0.265 precision, 0.191 recall, 0.241 mAP@0.5, and 0.133 mAP@0.5:0.95 (26.55, 19.08, 24.08, and 13.34 percentage points, respectively). The test partitions contain different frames and object counts, the clip-disjoint training set contains 69 fewer images, and the runs used Ultralytics 8.4.239 versus 8.4.242. These results motivate caution about the image-random estimate, but do not isolate the split protocol as the cause of the difference.

### TABLE VII — ADVERSE-FOLDER mAP BY TRAINING/SPLIT PROTOCOL

| Evaluation folder | Images | Objects | Image-random mAP@0.5 / mAP@0.5:0.95 | Clip-disjoint mAP@0.5 / mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| Rain | 286 | 475 | 0.282 / 0.113 | 0.236 / 0.097 |
| Sunset | 201 | 404 | 0.260 / 0.088 | 0.220 / 0.072 |
| Evening | 250 | 339 | 0.369 / 0.140 | 0.414 / 0.180 |
| Night | 310 | 262 | 0.237 / 0.062 | 0.221 / 0.076 |

The same full weather/lighting folders were evaluated with both checkpoints, but those folders are not clip-held-out. The pattern is mixed, and the checkpoints differ in training split, training image count, and Ultralytics patch version. These data do not support a claim that clip-disjoint training improves or degrades adverse-weather performance by itself.

### E. Qualitative Examples

In a manually checked Night example (`Vid_Pr_night_00000101.jpg`), one predicted pothole had confidence 0.336 and IoU 0.559 against its same-class ground-truth box, exceeding IoU 0.50 for that example. In another Night example (`Vid_Ca_night_00000145.jpg`), the label contains a pothole while the saved prediction has no detection, a false negative. These two cases illustrate possible success and failure modes; they are selected examples and do not estimate population performance. Adjacent frames shown in prediction galleries are correlated.

For the filename-prefix-disjoint checkpoint, the review cell selected the first sorted non-empty-label image and first empty-label image from each condition folder. At confidence 0.25, the labeled examples were missed: Rain `Vid_Ca_rain_00000002.jpg` (1 ground-truth box, 0 predictions; TP=0, FN=1, FP=0); Sunset `Vid_Ca_sunset_00000000.jpg` (1, 0; TP=0, FN=1, FP=0); Evening `Vid_Ca_evening_00000002.jpg` (2, 0; TP=0, FN=2, FP=0); and Night `Vid_Ca_night_00000035.jpg` (1, 0; TP=0, FN=1, FP=0). Same-class detections count as matches only at IoU ≥ 0.50. The selected empty-label images `Vid_Ca_rain_00000000.jpg`, `Vid_Ca_sunset_00000002.jpg`, `Vid_Ca_evening_00000000.jpg`, and `Vid_Ca_night_00000000.jpg` each had no predicted boxes. Since these examples were selected by sorted filename rather than random sampling, they are illustrative only and cannot estimate overall performance.

**[Insert Fig. 4 here: actual training/validation curves exported from the baseline run, such as `results.png`. Include the run name and indicate that the curves come from the 100-epoch YOLOv8n run.]**

**[Insert Fig. 5 here: actual confusion matrix and precision-recall curve from the Clear test evaluation. Add separate weather panels only if the matching plots were generated by the actual evaluation run. State each split in the caption.]**

Annotated prediction images from the filename-prefix-disjoint checkpoint have been generated for 286 Rain, 201 Sunset, 250 Evening, and 310 Night images at confidence threshold 0.25. They are saved in Drive under `pothole_project/predictions/yolov8n_video_disjoint/{rain,sunset,evening,night}/`. Individual examples from these new folders have not yet been reviewed against their labels.

**[Insert Fig. 6 here: a qualitative panel from actual saved prediction images, with at least one correct detection and one false negative. Include the corresponding ground-truth annotation alongside predictions and retain confidence scores. Do not use the Drive gallery screenshot alone if original image files can be exported cleanly.]**

## VI. Implementation Scope and Research Traceability

This section summarizes the components used in the experiments reported here.

### TABLE VIII — IMPLEMENTED COMPONENTS AND STATUS

| Component | Project implementation | Status |
|---|---|---|
| Dataset audit | Counts images, labels, background images, class boxes, and source prefixes; validates annotation structure and values | Completed for the local inventory |
| Split preparation | Creates seeded image-level split and clip-level directional video split, YAMLs, image lists, and JSON manifest | Generated; clip IDs are separated; validation/test share collection day 3 |
| Detector training | Fine-tunes pretrained, unmodified YOLOv8n for pothole and manhole-cover detection | Random split: 100 epochs; prefix split: early stopped at 72, best epoch 42 |
| Weather handling | Uses folder names to select condition-specific evaluation data | Metadata only; no weather classifier |
| Evaluation | Reports precision, recall, mAP@0.5 and mAP@0.5:0.95; saves plots and metrics | Random checkpoint across five splits; prefix checkpoint on Clear validation/test and four condition folders |
| Prediction review | Saves annotated examples and manually checks selected predictions against labels | Completed for selected Night examples |
| Checkpoint recovery | Saves best/last weights to Drive; utilities accept `last.pt` for resumption | Implemented; resume only an interrupted run |

The cited 2024 paper [2] provides background for the adverse-condition detection problem. All performance results in this manuscript come from the experiments listed in Section V.

## VII. Discussion

The two Clear-trained YOLOv8n checkpoints show condition-dependent performance. For the image-random checkpoint, adverse-folder mAP@0.5 ranges from 0.237 on Night to 0.369 on Evening. For the filename-prefix-disjoint checkpoint, it ranges from 0.220 on Sunset to 0.414 on Evening; its Clear test mAP@0.5 is 0.364. These are separate training runs and split protocols. The condition folders may contain correlated frames, and no claim is made that weather condition alone caused the observed differences.

The image-random Clear split may place adjacent frames from the same sequence in training, validation, and test. The separate clip-level video-disjoint run has a held-out Clear test mAP@0.5 of 0.364 and mAP@0.5:0.95 of 0.135. Its validation and test partitions use `Vid_3_Ca` and `Vid_3_Pr`, opposite-direction clips from the same collection day and road context. Thus, exact clips are held apart, but validation and test are not independent by collection day or location.

Other limitations include one seed per YOLOv8n split experiment, a small dataset, possible annotation-version differences, and lack of confidence intervals. The adverse-condition folders contain adjacent frames, so their image counts overstate the number of independent driving scenes. The image-random and prefix-split runs also used different Ultralytics patch versions (8.4.239 and 8.4.242, respectively). No statistical significance claim is made. No real-time or deployment claim is evaluated here.

## VIII. Conclusion and Next Experiments

This paper draft records two standard YOLOv8n runs trained on Clear images: one with an image-random split and one with directional video clips assigned to partitions. Both checkpoints were evaluated on the four adverse-condition folders. The clip-level split Clear test produced mAP@0.5 0.364 and mAP@0.5:0.95 0.135; its adverse-folder mAP@0.5 ranged from 0.220 on Sunset to 0.414 on Evening. These results remain preliminary because validation and test share collection day/road context, each split has one seed, software patch versions differ between runs, and the adverse folders contain correlated frames.

Next, export the actual figures and logs from Drive. For stronger validation, consider a day-grouped split with `Vid_1`, `Vid_2`, and `Vid_3` each assigned wholly to one partition; this would leave only one day group per partition and substantially reduce training data, so report the trade-off. Then consider repeated seeds and a matched Ultralytics version. Keep real adverse test images untouched during training and model selection.

## IX. Evidence and Author Checks Before Submission

| Check | Current status |
|---|---|
| Actual baseline metrics transcribed from Colab output | Done; verify against saved JSON/CSV before final submission |
| Original best checkpoint and last checkpoint archived in Drive | Reported saved; confirm files and preserve a backup |
| Clear split protocol and seed documented | Done; temporal overlap remains a limitation |
| Clip-level video-disjoint YOLOv8n checkpoint, Clear test, and four adverse-condition evaluations | Completed; clips are separate, but validation/test share collection day and road context |
| Confusion matrix, PR curve, and training graphs copied from actual run | Pending local export; artifacts reportedly exist in Drive evaluation folders |
| Prediction examples paired with ground truth | Partial; two Night cases manually checked |
| Dataset source version and license/reuse terms verified | Pending |
| `Vid_3_Ca` and `Vid_3_Pr` relation checked against dataset naming convention and timestamps | Completed; separate opposite-direction clips from same day ID |
| Repeated seeds or uncertainty intervals | Pending |
| All authors' names, affiliation, acknowledgements, and funding details | Pending; include only truthful information |
| IEEE target venue template and reference style checked | Pending |

### Figure and Screenshot Handling

Use screenshots only as evidence of actual project execution (for example, the Colab T4 environment and training log), not as substitutes for scientific plots. Export generated plots and prediction images at readable resolution. Remove account email, Drive owner names, access tokens, unrelated browser tabs, and other personal information from screenshots. Captions must say what data and run produced each image. Do not redraw or beautify a metric plot in a way that changes its values. Draw the system pipeline and the standard YOLOv8n architecture used in this project; clearly label conceptual schematics and do not show unimplemented modules as part of our detector.

## References

[1] B. Bučko, E. Lieskovská, K. Zábovská, and M. Zábovský, “Computer Vision Based Pothole Detection under Challenging Conditions,” *Sensors*, vol. 22, no. 22, Art. no. 8878, 2022, doi: 10.3390/s22228878.

[2] M. Jakubec, E. Lieskovská, B. Bučko, and K. Zábovská, “Pothole detection in adverse weather: leveraging synthetic images and attention-based object detection methods,” *Multimedia Tools and Applications*, vol. 83, pp. 86955–86982, 2024, doi: 10.1007/s11042-024-19723-6.

[3] Ultralytics, “Ultralytics YOLO documentation,” [Online]. Available: https://docs.ultralytics.com/. Accessed: **[insert access date and exact model/configuration page used]**.

---

## Provenance for This Draft

Project metrics and dataset counts were transcribed from `docs/experimental_results.md`, `docs/experimental_metrics.csv`, and `docs/dataset_audit.md`. The reference study is cited for background and methodological attribution. This document is an authoring scaffold; the student authors are responsible for checking all source claims, equations, references, figures, data permissions, and final IEEE formatting.
