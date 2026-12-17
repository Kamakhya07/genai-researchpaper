# How to Run the Pothole Detection Experiments

This runbook explains how to open and execute the project's YOLOv8 and RT-DETR notebooks in Google Colab, including the image-level and filename-prefix-disjoint experiments. Use a Colab GPU for detector training. The notebooks can be inspected in VS Code, but VS Code on the current laptop is not the configured training environment.

## Experiment and notebook map

| Experiment | Notebook | Initialization / split | Current evidence status |
|---|---|---|---|
| YOLO baseline | [`pothole_detection.ipynb`](../notebooks/pothole_detection.ipynb) | Pretrained YOLOv8n; Clear image-level split | Completed; metrics are recorded in [`experimental_results.md`](experimental_results.md) and [`experimental_metrics.csv`](experimental_metrics.csv). |
| YOLO filename-prefix-disjoint | Use the existing split/run cells and configuration described in [`experimental_results.md`](experimental_results.md); there is no separate YOLO disjoint notebook in this repository | Fresh pretrained YOLOv8n; 667 train / 193 validation / 192 Clear test images | Completed; actual metrics and split groups are recorded. |
| YOLOv8l model trial | [`next_models_colab.ipynb`](../notebooks/next_models_colab.ipynb) | Pretrained YOLOv8l; use the split selected in the notebook | Notebook code is present. Do not claim a completed run unless its Drive logs and metrics exist. |
| RT-DETR-l baseline | [`rtdetr_baseline_colab.ipynb`](../notebooks/rtdetr_baseline_colab.ipynb) | Pretrained RT-DETR-l; Clear image-level split | A collaborator reported training this baseline, but its actual metrics/checkpoint are not in this workspace. Collect them before reporting results. |
| RT-DETR-l filename-prefix-disjoint | [`rtdetr_video_disjoint_colab.ipynb`](../notebooks/rtdetr_video_disjoint_colab.ipynb) | Fresh pretrained RT-DETR-l; 667 / 193 / 192 Clear split | Notebook is prepared. Verify the Drive run folder and saved metrics to determine whether training is complete. |

`next_models_colab.ipynb` also includes a YOLOv8l section. YOLOv8l is a separate, larger model from the YOLOv8n runs recorded in the results table. Do not label the YOLOv8n results as YOLOv8l results.

## 1. Prepare the files and Google Drive

1. Keep the original dataset in Google Drive at `My Drive/Potholes_dataset/`, with these folders inside it: `Clear_weather`, `Rain`, `Sunset`, `Evening`, and `Night`.
2. Create or use `My Drive/pothole_project/` for split files, logs, checkpoints, metrics, graphs, and predictions.
3. In the Drive project folder, confirm these files exist before training:

   - `data_splits/clear_weather.yaml` for the image-level baseline.
   - `data_splits/clear_video_disjoint.yaml` for the filename-prefix-disjoint runs.
   - Condition YAML files such as `test_rain.yaml`, `test_sunset.yaml`, `test_evening.yaml`, and `test_night.yaml` for weather-folder evaluation.
   - The train, validation, and test image-list files referenced by the YAML files.

4. If the split files do not exist, open `pothole_detection.ipynb` in Colab and run its dataset-preparation/check cells. The source helper can also be run from the project root:

   ```bash
   !python /content/Pothole-Detection/src/prepare_dataset.py \
     --dataset-root /content/drive/MyDrive/Potholes_dataset \
     --output-dir /content/drive/MyDrive/pothole_project/data_splits \
     --seed 42
   ```

   Inspect the generated manifest and YAML before training. The filename-prefix-disjoint Clear split should report 667 train, 193 validation, and 192 test images. Its groups are train: `Vid_1_Ca`, `Vid_1_Pr`, `Vid_2_Ca`, `Vid_2_Pr`; validation: `Vid_3_Ca`; test: `Vid_3_Pr`.

5. Do not upload the dataset or `.pt` checkpoints to GitHub. Keep them in Drive or other storage allowed by the dataset terms.

## 2. Open a notebook and select a GPU

1. Open the project in VS Code to review the notebook and its matching guide. Upload/open the `.ipynb` in Google Colab, or open its Drive copy with Colab.
2. In Colab, choose **Runtime → Change runtime type → T4 GPU** (or another available NVIDIA GPU) and save.
3. Run the dependency-install cell and the Google Drive mount/setup cell at the top of the notebook.
4. Run the GPU check. Continue with training only if it reports `CUDA available: True` and displays an NVIDIA GPU. Free Colab GPU availability and session duration vary; save outputs to Drive so they persist after a runtime reset.
5. Run cells in order. Avoid **Run all** when the notebook contains training cells: inspect the paths and run configuration before starting a potentially long training run.

After a runtime reset, reinstall dependencies, remount Drive, and rerun path/GPU/split checks. Colab memory is temporary; Drive checkpoints and logs persist.

## 3. YOLOv8n image-level baseline

Open `notebooks/pothole_detection.ipynb` and run the setup, dataset inspection, training, and evaluation sections in order. Use `clear_weather.yaml`; this is the existing image-level split and can place neighboring video frames in different partitions.

The recorded run used pretrained `yolov8n.pt`, 100 requested epochs, image size 640, batch size 16, AdamW with initial learning rate 0.01, seed 42, and a Tesla T4. The exact saved Ultralytics arguments are the source of truth if they differ from these notes.

Expected Drive output location:

```text
MyDrive/pothole_project/results/yolov8_baseline/
  weights/best.pt
  weights/last.pt
  results.csv
  args.yaml
  results.png
  confusion_matrix.png
  PR_curve.png
```

The notebook evaluates the held-out Clear test split and evaluates the same clear-trained checkpoint on the available Rain, Sunset, Evening, and Night condition folders. These condition-folder evaluations are not new weather-specific training runs. The actual baseline metrics are in `docs/experimental_metrics.csv`.

## 4. YOLOv8n filename-prefix-disjoint experiment

This is a separate model run; initialize a **fresh** pretrained `yolov8n.pt`. Do not resume the image-level baseline checkpoint. Use `clear_video_disjoint.yaml`, not `clear_weather.yaml`, and write to a separate run directory.

The recorded command settings were 100 requested epochs, 640-pixel images, batch size 16, AdamW, initial learning rate 0.01, seed 42, and patience 30. Training early-stopped at epoch 72; its best checkpoint was at epoch 42. The actual Ultralytics run arguments take precedence if you reproduce it with different package versions.

Equivalent Colab code, after the dataset YAML and GPU have been checked:

```python
from ultralytics import YOLO

data_yaml = "/content/drive/MyDrive/pothole_project/data_splits/clear_video_disjoint.yaml"
model = YOLO("yolov8n.pt")  # fresh pretrained initialization
train_results = model.train(
    data=data_yaml,
    epochs=100,
    imgsz=640,
    batch=16,
    optimizer="AdamW",
    lr0=0.01,
    seed=42,
    patience=30,
    device=0,
    project="/content/drive/MyDrive/pothole_project/results",
    name="yolov8n_video_disjoint",
)
```

If a run directory with that name already exists, inspect it first and choose a new `name` for a new experiment. Do not overwrite or mix results from another split.

Expected outputs are under `MyDrive/pothole_project/results/yolov8n_video_disjoint/`, with `weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml`, training plots, and an evaluation subfolder. The recorded Clear test metrics and condition-folder metrics are in `docs/experimental_metrics.csv` and `docs/experimental_results.md`.

This is filename-prefix/clip-disjoint for the Clear split, not day-, session-, or location-disjoint. Validation and test use opposite directions from the same `Vid_3` collection-day context. The adverse weather folders were evaluated separately and contain temporally related frames; do not call those weather-folder tests video-disjoint without verifying their image lists.

## 5. YOLOv8l trial

Open `notebooks/next_models_colab.ipynb` and use its **Train YOLOv8l** section. It loads pretrained `yolov8l.pt`, which is substantially larger than YOLOv8n and may exceed the memory available on a free T4 with a large batch. Start with the notebook's conservative batch setting; lower it only if there is an out-of-memory error and record the actual change.

Use a dedicated run name such as `yolov8l_video_disjoint` or `yolov8l_random_split`, matching the YAML actually selected. The model name and the YAML split must appear in the saved `args.yaml` and research notes. Do not report YOLOv8l as completed unless `best.pt`, `results.csv`, `args.yaml`, and evaluation metrics are present in Drive.

## 6. RT-DETR-l baseline

Open `notebooks/rtdetr_baseline_colab.ipynb`. This notebook uses the Ultralytics RT-DETR API and pretrained `rtdetr-l.pt` on the Clear image-level YAML. It is a separate model from YOLOv8n and YOLOv8l.

The notebook's planned starting configuration is 100 epochs, image size 640, batch size 2, seed 42, and Ultralytics optimizer selection `auto`. Confirm the actual optimizer and learning rate from `args.yaml` after training. If GPU memory runs out, lower batch size and use a new run name; do not overwrite the first run.

Expected output path:

```text
MyDrive/pothole_project/results/rtdetr_l_random_split/
```

The notebook evaluates Clear test plus Rain, Sunset, Evening, and Night condition YAMLs and can save prediction images. Run evaluation from the saved `weights/best.pt`. If a teammate already trained this model, copy the actual run's `args.yaml`, `results.csv`, metrics JSON/CSV, and checkpoint location into the project record; do not recreate missing metrics by inference from screenshots.

More detail is in [`rtdetr_baseline_colab_guide.md`](rtdetr_baseline_colab_guide.md).

## 7. RT-DETR-l filename-prefix-disjoint run

Open `notebooks/rtdetr_video_disjoint_colab.ipynb`. Verify the split cell reports 667/193/192 Clear images and no filename-prefix overlap. Train a new model from pretrained `rtdetr-l.pt`; do not continue from the random-split RT-DETR-l checkpoint.

The notebook uses a separate run directory:

```text
MyDrive/pothole_project/results/rtdetr_l_video_disjoint/
```

Run the GPU check, path checks, split checks, training cell, evaluation cells, then optional prediction cells. The evaluation includes the Clear video-prefix test and the weather-condition folders. Its guides distinguish these folder evaluations from genuinely clip-held-out weather tests. Resume only from this run's own `train/weights/last.pt`; if `best.pt` and a completed `results.csv` exist, skip training and evaluate the checkpoint instead.

More detail is in [`rtdetr_video_disjoint_colab_guide.md`](rtdetr_video_disjoint_colab_guide.md).

## 8. Resume after a Colab interruption

1. Reconnect to Colab, reinstall dependencies, mount Drive, and rerun only the setup, path, GPU, and split-validation cells.
2. Inspect the exact model run directory in Drive. If `weights/best.pt` exists and training completed, skip training and continue with evaluation/prediction.
3. If training was interrupted and that same run has `weights/last.pt`, use the notebook's resume cell. Never resume a YOLO run with an RT-DETR checkpoint, or a random-split run with a disjoint-split checkpoint.
4. After resuming or completing, save `args.yaml`, `results.csv`, checkpoints, actual metrics, and plots to the same named Drive run folder.

## 9. Evaluation, plots, and predictions

For every experiment, preserve the evaluation YAML and split. Run validation with plots enabled. Ultralytics writes actual metrics and figures into the evaluation output directory, including confusion matrices and precision-recall curves. The training run's `results.png` is generated from training logs; it is not interchangeable with an evaluation plot.

Record at minimum: images and ground-truth instances, precision, recall, mAP50, mAP50–95, model/checkpoint, split YAML, confidence/IoU settings if changed, package versions, GPU, run path, and any resume or memory changes. Save prediction images and manifests under the experiment-specific folder, not in the dataset source folders.

Keep comparisons separate by model and split. For example, YOLOv8n image-level vs YOLOv8n prefix-disjoint uses different training and test examples; RT-DETR-l metrics must come from its own saved run. Do not compare them as controlled architecture comparisons unless the data split, test images, training conditions, software, and settings are sufficiently matched.

## 10. GitHub and artifact policy

Commit source code, notebooks, guides, and small reviewed metric tables. Do not commit `Potholes_dataset/`, Drive credentials, `.env` files, `.pt` weights, temporary Colab ZIPs, or full generated prediction/result folders. Keep actual checkpoints and detailed run artifacts in the authorized Drive project folder. Before publishing RT-DETR results, verify the metrics against the collaborator's saved evaluation files.

## Current verified status

- YOLOv8n image-level baseline and filename-prefix-disjoint training/evaluation have actual recorded metrics.
- YOLOv8l notebook code is present; the current experiment record does not establish a completed YOLOv8l run.
- RT-DETR-l baseline and filename-prefix-disjoint notebooks/guides are present. The current local result record does not include verified RT-DETR-l metrics or checkpoints.
- The project contains no trained weights in Git. Always use the actual saved Drive artifacts for predictions and evaluation.
