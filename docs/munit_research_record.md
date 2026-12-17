# MUNIT Rain Pilot: Experiment Record

This document is the running research log for the project's MUNIT Rain pilot. It separates observed setup facts from steps that have not run yet. Update it from actual Colab output after each stage; do not fill pending fields with estimates.

## 1. Experiment identity and scope

| Field | Record |
|---|---|
| Experiment ID | `MUNIT-Rain-clip-pilot-01` |
| Goal | Generate candidate Rain-style images from Clear training frames, then test whether reviewed synthetic training examples help a YOLOv8n detector on a held-out Rain clip |
| Translation implementation | Compact PyTorch MUNIT reimplementation in `src/munit/`; not the original NVIDIA repository |
| Detector | Standard Ultralytics YOLOv8n; no modified YOLO architecture in this experiment |
| Current stage | Colab setup and split verification completed; caching/evaluation/training status to be updated from the active notebook |
| Research status | In progress; no MUNIT training result or MUNIT-augmented detector result is available yet |

This is a project-specific methodological adaptation of the 2024 study, not an exact reproduction of its BDD100K-based MUNIT experiment. The pilot uses local pothole-dataset weather clips, smaller images, and a short run. Cite the paper as related work, not as the source of this project's experimental results.

## 2. Split and data protocol

| Role | Data selected | Observed count/path |
|---|---|---|
| MUNIT source domain A | Clear training image list from the Clear clip-disjoint split | List path observed: `/content/drive/MyDrive/pothole_project/data_splits/clear_video_train.txt`; cached image count still requires confirmation from the cache cell |
| MUNIT target style domain B | Rain `Vid_Ca` images | 130 images reported by the notebook split check |
| Matched Rain evaluation subset | Rain `Vid_Pr` images | 156 images reported by the notebook split check |
| Existing Clear-trained detector | YOLOv8n video-disjoint `best.pt` | `/content/drive/MyDrive/pothole_project/results/yolov8n_video_disjoint/weights/best.pt` |

Only Clear training frames are eligible as translation sources. Rain `Vid_Pr` must stay out of MUNIT training and synthetic generation; it is reserved for evaluation. The earlier full-Rain-folder score and the new `Vid_Pr` score are different evaluations and must not be substituted for one another.

The Clear split is filename-prefix clip-disjoint, but validation and test share collection-day/road context. The Rain style and evaluation subsets are separated by the `Ca` and `Pr` filename prefixes. Describe the pilot as clip-separated; do not claim day-, session-, or location-independent evaluation.

## 3. Colab setup observations

| Step | Observed result | Status |
|---|---|---|
| Dependency installation | `%pip install -q ultralytics pyyaml pillow matplotlib` completed in about 12 seconds | Completed; installed package versions not yet recorded |
| Drive mount | `Mounted at /content/drive` | Completed |
| Project source extraction/location | `/content/Pothole-Detection`; MUNIT trainer file found | Completed |
| GPU | Tesla T4 | Available in the reported session |
| PyTorch | `2.14.1+cu130` | Observed |
| Clear training-list path | `/content/drive/MyDrive/pothole_project/data_splits/clear_video_train.txt` | Found |
| Existing YOLOv8n checkpoint | `/content/drive/MyDrive/pothole_project/results/yolov8n_video_disjoint/weights/best.pt` | Found |
| Rain target/evaluation inventory | `Vid_Ca` = 130; `Vid_Pr` = 156 | Verified by notebook check |
| Python version | Not recorded in the shared output so far | Pending |
| GPU memory | Not recorded in the shared output so far | Pending |

## 4. Planned pilot configuration

These are the notebook's configured values, not completed-run observations:

| Setting | Planned value |
|---|---|
| MUNIT input | 256 x 256, aspect-preserving resize with padding |
| Batch size | 1 |
| Training updates | 2,000 total steps; checkpoint every 500 steps |
| Base channels | 32 |
| Style dimension | 8 |
| Content residual blocks | 2 |
| Discriminator | Two multi-scale discriminators, 32 base channels, two scales |
| Optimizer | Adam, learning rate 0.0001, betas (0.5, 0.999) |
| Seed | 42 |
| Candidate source images | Clear training only; the notebook initially selects up to 100. If reduced for a short pilot, record the actual count and edit the notebook before translation. |
| Target condition | Rain |
| Candidate review | All candidates begin as `pending`; each must be accepted or rejected by a human before detector training |

The settings are deliberately much smaller than the paper's reported MUNIT training scale. Record the actual command/config saved by the run, especially if any setting is changed to fit the available GPU session.

## 5. Step-by-step run log

### Step A - Cache the training/style images

- Purpose: copy Clear training images and labels plus Rain `Vid_Ca` images from Drive to Colab local storage to avoid slow repeated Drive reads.
- Held-out Rain `Vid_Pr` images must not be copied to the MUNIT target folder.
- Status: completed.
- Clear training images cached: **667**.
- Rain `Vid_Ca` style images cached: **130**.
- Errors or warnings: none reported.

### Step B - Evaluate the existing YOLOv8n baseline on Rain `Vid_Pr`

- Purpose: produce the baseline score on the exact Rain clip reserved for later evaluation of the MUNIT-augmented detector.
- Weights: `/content/drive/MyDrive/pothole_project/results/yolov8n_video_disjoint/weights/best.pt`.
- Evaluation YAML: `/content/drive/MyDrive/pothole_project/data_splits/rain_pr_heldout_test.yaml`.
- Images and objects: **156 images, 334 instances, 48 background images**.
- Precision: **0.4132337302**.
- Recall: **0.2834213928**.
- mAP@0.5: **0.2775511164**.
- mAP@0.5:0.95: **0.1129304863**.
- Per-class output: pothole (107 images, 277 instances; P=0.410, R=0.354, mAP50=0.330, mAP50-95=0.129); manhole cover (30 images, 57 instances; P=0.417, R=0.213, mAP50=0.225, mAP50-95=0.0967).
- Metrics JSON and plots: `/content/drive/MyDrive/pothole_project/results/munit_pilot/evaluations/baseline_rain_pr/` (the Colab output resolved this shared folder through a Drive shortcut).
- Runtime: Tesla T4, 14,913 MiB reported; Python 3.13.18; PyTorch 2.14.1+cu130; Ultralytics 8.4.244.
- Evaluation warning: Drive image access was slow; 1.6 MB/s reported. Evaluation completed. Ultralytics installed `faster-coco-eval==1.8.1` during the run and printed a restart/rerun warning after evaluation; the reported evaluation completed successfully.

### Step C - Train MUNIT

- Status: **completed 2,000 steps**; Colab confirmed saved step 2,000.
- Elapsed training time reported in the final CSV row: **627.37 seconds** (about 10 minutes 27 seconds; training timer, not overall Colab session time).
- Actual source/target counts: **667 Clear train images / 130 Rain `Vid_Ca` images**.
- GPU: **Tesla T4**; PyTorch **2.14.1+cu130**; Python **3.13.18**. The baseline evaluation in the same session reported Ultralytics **8.4.244**.
- MUNIT config observed in the checkpoint: 256 px; batch 1; 2,000 steps; learning rate 0.0001; base channels 32; style dimension 8; two residual blocks; discriminator channels 32; two discriminator scales; loss weights GAN=1, image=10, content=1, style=1; seed 42; CUDA device.
- Loss CSV: `/content/drive/MyDrive/pothole_project/results/munit_pilot/rain/losses.csv`; **2,000 rows**.
- Final logged row (step 2,000): D_A=0.182756, D_B=0.160966, G_adv=0.564300, image reconstruction=0.072541, content reconstruction=0.279308, style reconstruction=1.549584, G_total=3.118603.
- Checkpoint: `/content/drive/MyDrive/pothole_project/results/munit_pilot/rain/checkpoint_latest.pt`; saved step verified as 2,000. SHA-256: **pending**.
- Interruptions/resume/changed settings: no interruption or resume was reported; configured values were used.

These are generator/discriminator training losses, not pothole-detection metrics and not proof that translated images preserve labels. Candidate images and provisional boxes still require visual review.

Required output location from the notebook:

```text
MyDrive/pothole_project/results/munit_pilot/rain/
  config.json
  losses.csv
  checkpoint_latest.pt
```

### Step D - Generate synthetic Rain candidates

- Status: **candidate generation completed**; the notebook selected 20 Clear training images.
- Actual Clear training source count translated: **20**.
- Rain variants per source: **1 configured**.
- Candidate image/label folder: `/content/drive/MyDrive/pothole_project/results/munit_pilot/rain_candidates/images/` and `.../labels/`.
- Review manifest path: `/content/drive/MyDrive/pothole_project/results/munit_pilot/rain_candidates/review_manifest.csv`.
- Checkpoint hash and translation config: recorded by the translator in `translation_config.json`/manifest; copy values into this log after confirming those files.
- Held-out Rain `Vid_Pr` exclusion: translation command used the Clear training image list; Rain `Vid_Pr` was not used as MUNIT input or source content.

Candidate labels are provisional: the translator letterboxes the Clear image and transforms the original YOLO boxes through the same resize/padding geometry. Visual content may still shift, disappear, or change. Therefore, no candidate is training-ready until its image and box are reviewed.

### Step E - Human review gate

- Total generated candidates: **20** (not yet individually verified from manifest row count).
- Accepted: **pending**.
- Rejected: **pending**.
- Still pending: **pending; must be zero before detector-data preparation**.
- Reviewer(s) and review date: **pending**.
- Initial visual observations from three displayed candidates: all show strong blur/distortion and broad gray letterbox bands; they do not look like usable Rain-style augmentations. The first two displayed Clear sources have no visible object boxes; the third has one small pothole box, with its mapped box visible on the candidate but image quality remains poor. These examples should be marked rejected. The remaining candidates still need individual inspection before final counts are recorded.

Do not run detector-data preparation while any candidate remains `pending`. Never approve a candidate solely because it looks rainy; check that pothole identity, position, and bounding-box alignment remain valid.

### Step F - Train and evaluate the MUNIT-augmented YOLOv8n

- Status: **not started; only after Step E is complete**.
- Augmented training YAML and approved synthetic count: **pending**.
- Model initialization/training settings: **pending**.
- Best/last weights and results CSV: **pending**.
- Evaluation must use the same held-out Rain `Vid_Pr` list as Step B.
- Precision, recall, mAP@0.5, and mAP@0.5:0.95: **pending**.
- Confusion matrix, PR curve, and prediction examples: **pending**.

The unmodified Clear-trained YOLOv8n baseline and the MUNIT-augmented model must be evaluated on the same held-out images. Do not change the test data or tune settings based on repeated inspection of that test score.

## 6. Current observation summary

Drive mounting, source extraction, GPU detection, data-path verification, local image caching, and matched baseline evaluation on Rain `Vid_Pr` succeeded. Colab reported a Tesla T4 with PyTorch 2.14.1+cu130 and Ultralytics 8.4.244. The cache contains 667 Clear training images and 130 Rain `Vid_Ca` target-style images. The held-out `Vid_Pr` subset contains 156 images and 334 instances. Its YOLOv8n baseline result is P=0.4132, R=0.2834, mAP@0.5=0.2776, and mAP@0.5:0.95=0.1129. MUNIT training and all subsequent stages still require actual output before completion.

## 7. Result comparison table (fill only from saved outputs)

| Model/run | Training data | Evaluation subset | Images / objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Evidence path |
|---|---|---|---:|---:|---:|---:|---:|---|
| YOLOv8n video-disjoint baseline | Clear video-disjoint train | Rain `Vid_Pr` | 156 / 334 | 0.4132 | 0.2834 | 0.2776 | 0.1129 | Drive `results/munit_pilot/evaluations/baseline_rain_pr/` |
| YOLOv8n plus reviewed MUNIT Rain candidates | Clear train plus accepted synthetic images | Same Rain `Vid_Pr` | Pending | Pending | Pending | Pending | Pending | Pending |

## 8. Research interpretation and limitations

- No MUNIT-generated images, MUNIT training output, or MUNIT-augmented detector result has been reported yet.
- This pilot trains a project-specific MUNIT implementation on local weather clips rather than the large external weather-domain corpus used by the reference study.
- The planned 256-pixel/2,000-step pilot is resource-limited and is not an exact method reproduction.
- Synthetic labels are provisional and require visual review; MUNIT translation may not preserve pothole geometry.
- The `Ca`/`Pr` clip holdout does not establish independence by collection day, route, or location.
- Adverse driving-video frames can be temporally correlated.
- Report actual data counts, package versions, hardware, configurations, and artifacts with every result. Do not report a metric without a saved evaluation output.

## References

- Huang, X., Liu, M.-Y., Belongie, S., and Kautz, J., "Multimodal Unsupervised Image-to-Image Translation," ECCV, 2018. <https://openaccess.thecvf.com/content_ECCV_2018/html/Xun_Huang_Multimodal_Unsupervised_Image-to-Image_Translation_ECCV_2018_paper.html>
- Jakubec, M., LieskovskÃ¡, E., BuÄko, B., and ZÃ¡bovskÃ¡, K., "Pothole detection in adverse weather: leveraging synthetic images and attention-based object detection methods," *Multimedia Tools and Applications*, 2024. <https://doi.org/10.1007/s11042-024-19723-6>
