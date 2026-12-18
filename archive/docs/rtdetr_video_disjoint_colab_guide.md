# RT-DETR-l Video-Disjoint Run: Colab Guide

This guide accompanies [`notebooks/rtdetr_video_disjoint_colab.ipynb`](../notebooks/rtdetr_video_disjoint_colab.ipynb). It trains a **new** pretrained Ultralytics RT-DETR-l checkpoint on the Clear filename-prefix clip-disjoint split, then evaluates it on that split's Clear test list and the existing full Rain, Sunset, Evening, and Night folders.

The friend has already completed the RT-DETR-l random image-level baseline. This is a separate run: it must start from pretrained `rtdetr-l.pt`, not continue/resume the random-split checkpoint. Its run folder is separate so neither experiment's weights, logs, or metrics are overwritten.

## 1. Files and Drive access needed

Share these existing Google Drive folders with the person running the notebook:

- `Potholes_dataset`
- `pothole_project`

The `pothole_project/data_splits/` folder must contain:

- `clear_video_disjoint.yaml`
- The train, validation, and test image-list text files referenced by that YAML
- `test_rain.yaml`, `test_sunset.yaml`, `test_evening.yaml`, and `test_night.yaml`
- The split manifest, if available

The shared folders can be added as shortcuts to the runner's My Drive. If the paths differ, update `DATASET_ROOT` and `PROJECT_ROOT` in the notebook setup cell. Do not upload private dataset files or model weights to GitHub.

## 2. Open and configure Colab

1. Open `notebooks/rtdetr_video_disjoint_colab.ipynb` from VS Code or upload it to Google Drive and open it with Google Colab.
2. Choose **Runtime > Change runtime type > T4 GPU** (or another available NVIDIA GPU) and save.
3. Run the notebook cells from top to bottom. Do not click **Run all** because the notebook contains a manual guard against overwriting an existing run.
4. Confirm the GPU cell reports `CUDA available: True` and prints the GPU name. Stop if it reports CPU.
5. Confirm the split check reports 667 train, 193 validation, and 192 Clear test images, with the expected prefix groups and no group overlap.

Colab GPU access and quotas can vary by account. If a GPU is unavailable or the T4 runs out of memory, wait for access or use another authorized GPU runtime. Do not train this model on CPU for the research run.

## 3. Training configuration

The notebook intentionally matches the RT-DETR-l random-baseline notebook settings where practical, changing only the Clear split and output location. If the friend customized her baseline, use its saved `args.yaml` to confirm the actual settings; the baseline notebook itself is not required:

| Setting | Value |
|---|---|
| Model initialization | Ultralytics pretrained `rtdetr-l.pt` |
| Clear split | Filename-prefix clip-disjoint YAML |
| Train / validation / test | 667 / 193 / 192 images |
| Epoch limit | 100 |
| Image size | 640 |
| Batch size | 2 (reduce to 1 only after an OOM, and record the change) |
| Optimizer | `auto`; record actual selection from `args.yaml` and logs |
| Seed | 42 |
| Patience | 30 |
| Deterministic CUDA option | Disabled, matching RT-DETR CUDA baseline configuration |
| Ultralytics | 8.4.239, pinned to the RT-DETR baseline notebook |

The new run starts from the public pretrained checkpoint, not from the completed random-split RT-DETR weights. This ensures the training images follow the video-disjoint protocol. Do not change hyperparameters after inspecting the held-out test metrics and then report that same test set as untouched.

## 4. Output folders

The notebook writes the new run and evaluation artifacts under:

```text
MyDrive/pothole_project/results/rtdetr_l_video_disjoint/
  train/weights/best.pt
  train/weights/last.pt
  train/results.csv
  train/args.yaml
  evaluations/
    metrics_by_condition.csv
    clear_video_test/metrics.json
    rain/metrics.json
    sunset/metrics.json
    evening/metrics.json
    night/metrics.json
  predictions/
    clear_test/
    rain/
    sunset/
    evening/
    night/
    prediction_manifest.json
```

Ultralytics also saves training curves, confusion matrices, PR curves, and predictions JSON files in the run/evaluation folders. Actual metrics are written from the model evaluation output; the notebook does not contain pre-filled metric results.

## 5. Resuming and avoiding duplicate training

If Colab disconnects during training, reconnect, rerun setup/path/GPU/split-check cells, and run the resume cell only if `train/weights/last.pt` exists and training did not finish. Resume uses the checkpoint within this video-disjoint run. Do not point it to the friend's random-split checkpoint.

If `train/weights/best.pt` exists and `results.csv` shows the run completed or early-stopped, skip training and run evaluation/prediction cells. If `RUN_DIR` already exists, inspect it before proceeding; the notebook refuses to overwrite it. If a genuinely new run is required, set a new run name and document why.

## 6. Results to record for the paper

Copy actual values and files from Drive after the run:

- Model name and initialization (`RT-DETR-l`, `rtdetr-l.pt`)
- Split groups, image counts, and class-box counts from `clear_video_disjoint.yaml` and manifest
- Requested and completed epochs, best epoch, batch, image size, optimizer and learning rate selected, seed, patience, and runtime
- Colab GPU model and GPU memory, Python, PyTorch, CUDA, and Ultralytics versions
- Clear video-disjoint test and each adverse-folder image count, object count, precision, recall, mAP@0.5, and mAP@0.5:0.95
- Actual training curves, confusion matrices, PR curves, prediction JSONs, and prediction examples
- Any OOM, runtime disconnect, resumed run, or batch-size adjustment

Keep the labels explicit: **RT-DETR-l / random image split** for the completed baseline and **RT-DETR-l / filename-prefix clip-disjoint** for this new run. Compare them descriptively because the Clear test images differ. The clip split separates directional filename prefixes, but `Vid_3_Ca` validation and `Vid_3_Pr` test share collection-day and road context; it is not day-, session-, or location-disjoint. The adverse condition folders contain video frames and may have temporal correlation.

Do not call this an RT-DETR implementation of the 2024 paper's modified YOLO architecture. This experiment only changes the split protocol for the standard Ultralytics RT-DETR-l detector. The friend's baseline and this disjoint run should be reported in separate rows in `experimental_metrics.csv` and the manuscript.

## 7. VS Code use

In VS Code, open the project folder and the notebook/guide side by side. Install Microsoft's Python and Jupyter extensions if missing. VS Code is used here to edit and review the files; execute the notebook in Colab to use its GPU and Google Drive mount. The local Windows Python alias is currently inaccessible, so local model training is not the intended route.

Keep the dataset, Google credentials, and large `.pt` files out of GitHub. Store the notebook source and this guide in the repository; keep run artifacts in the authorized Drive folder.
