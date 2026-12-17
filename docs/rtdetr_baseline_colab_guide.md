# RT-DETR-l Baseline: Google Colab Guide

This guide accompanies [`notebooks/rtdetr_baseline_colab.ipynb`](../notebooks/rtdetr_baseline_colab.ipynb). It trains one pretrained **RT-DETR-l** model using the existing random image-level Clear split, then evaluates that checkpoint on the Clear test list and the available Rain, Sunset, Evening, and Night folders.

This is the requested initial RT-DETR-l run. A later experiment can train RT-DETR-l on `clear_video_disjoint.yaml`; keep that run in a separate output folder. Do not mix the random-split and video-prefix-split metrics. The earlier YOLOv8n numbers are a contextual baseline, but settings differ, especially batch size and optimizer selection, so describe any comparison carefully.

## 1. Share and open the files

Share the `Potholes_dataset` and `pothole_project` Drive folders with the person running Colab. The project folder should contain:

- `data_splits/clear_weather.yaml`
- `data_splits/test_rain.yaml`
- `data_splits/test_sunset.yaml`
- `data_splits/test_evening.yaml`
- `data_splits/test_night.yaml`

Give edit permission only if the teammate will save outputs into the shared project folder. They can add shortcuts to the shared folders to My Drive or update the paths in the notebook. Do not upload the dataset or model weights to GitHub.

Open `notebooks/rtdetr_baseline_colab.ipynb` in Google Colab. Select **Runtime → Change runtime type → GPU**. Colab GPU capacity and account usage limits vary, so if no GPU is available, stop and try later or use another authorized GPU runtime. Do not proceed with the training cell on CPU.

## 2. Run setup and check data

Run the dependency installation cell, then mount Drive and verify the path variables. Run the GPU check; it must print CUDA available as `True` and show the assigned GPU. Then inspect the YAML. Expected image-list counts for the existing random split are Clear train 736, validation 158, and test 158. This partition is image-level and may place adjacent frames from the same sequence in different splits.

If a YAML or image-list file is missing, do not train. Ask the project owner to regenerate/share the split files rather than silently selecting another split.

## 3. Train RT-DETR-l

The notebook loads pretrained Ultralytics `rtdetr-l.pt` using the `RTDETR` API. The default run uses:

| Setting | Value |
|---|---|
| Dataset YAML | `clear_weather.yaml` |
| Epoch limit | 100 |
| Image size | 640 |
| Batch size | 2 (conservative starting value for a T4) |
| Optimizer | Ultralytics `auto`; record the actual optimizer and learning rate from saved run arguments/logs |
| Seed | 42 |
| CUDA deterministic mode | Disabled for RT-DETR CUDA training; seed still controls supported random operations |

The actual optimizer selection, early stopping epoch, runtime, and GPU model must be recorded from the run. If it runs out of memory, lower batch size to 1 and start a new unique run; record the change. Never overwrite an earlier run. Results are saved to:

```text
MyDrive/pothole_project/results/rtdetr_l_random_split/
```

The folder should contain `weights/best.pt`, `weights/last.pt`, `results.csv`, training plots, and the Ultralytics run configuration. Training can be lengthy, and free Colab sessions may be interrupted. The notebook saves to Drive and includes a resume cell for an interrupted run with a valid `last.pt`.

## 4. Evaluate the saved checkpoint

After training, run the evaluation cell. It loads `best.pt` and evaluates on:

1. `clear_weather.yaml` with `split='test'` — held-out Clear test images.
2. The four condition YAML files with `split='test'` — the entire corresponding adverse-condition folder.

The weather-folder tests reuse the same Clear-trained checkpoint; no additional weather-specific models are trained. The condition name comes from the dataset YAML/folder, not a model prediction. These folders contain consecutive frames and should not be treated as independent driving events.

The notebook saves the actual precision, recall, mAP@0.5, and mAP@0.5:0.95 returned by Ultralytics to JSON/CSV, plus confusion matrix and PR plots under:

```text
MyDrive/pothole_project/results/rtdetr_l_random_split/evaluations/
```

The notebook also saves annotated predictions for all five conditions under:

```text
MyDrive/pothole_project/results/rtdetr_l_random_split/predictions/
  clear_test/
  rain/
  sunset/
  evening/
  night/
  prediction_manifest.json
```

Clear predictions use the held-out 158-image Clear test list, not the Clear training folder. Rain, Sunset, Evening, and Night predictions use every image in their respective folders. The notebook uses prediction confidence 0.25 and image size 640. The manifest records input counts and output directories. Prediction images are qualitative evidence; the evaluation metrics above are the quantitative results.

## 5. Recover after interruption

If Colab resets, install dependencies again, mount Drive, and restore the path variables. Check the run directory before training. If the run was interrupted and `weights/last.pt` exists, use the resume cell. If `best.pt` exists and the training log shows all epochs completed, skip training and run evaluation. Do not click **Run all**; it could start another training run.

## 6. Results to record

Record these fields from the actual run; do not fill unknown values from assumptions:

| Category | Record |
|---|---|
| Data | Dataset source/version, `clear_weather.yaml`, split image counts (train/val/test), object counts per class, empty-label count, and the Rain label-count discrepancy noted in `dataset_audit.md` |
| Training setup | Model name (`RT-DETR-l`), pretrained checkpoint (`rtdetr-l.pt`), epochs requested/completed, image size, batch size, optimizer actually selected, learning rate, seed, patience/early stopping, Ultralytics/PyTorch/Python versions |
| Hardware | Colab GPU model, reported GPU RAM, CUDA availability, runtime duration, any OOM, disconnect, restart, or resume event |
| Training outputs | Drive run path, `args.yaml`, `results.csv`, training curves, `weights/best.pt`, `weights/last.pt` |
| Evaluation metrics | For Clear test, Rain, Sunset, Evening, and Night: images, ground-truth objects, precision, recall, mAP@0.5, and mAP@0.5:0.95; keep the actual `metrics.json`/CSV files |
| Evaluation plots | Confusion matrix and precision-recall curve for each evaluated split, with filenames and split names |
| Qualitative predictions | Output path for each condition, representative true positive, false positive, and false negative examples where verified against labels; preserve the original image and corresponding label |

Keep the run labeled **RT-DETR-l / random image split**. The later video-prefix run must have its own directory, configuration, and metrics. Do not compare those runs as if they used the same split.

## 7. Open and edit the project in VS Code

1. Install [Visual Studio Code](https://code.visualstudio.com/) if it is not installed.
2. Open PowerShell and run:

   ```powershell
   code "D:\TY\RESEARCH PROJECT"
   ```

   Or in VS Code, choose **File → Open Folder…** and select the project root folder.

3. In Extensions, install **Python** (Microsoft) and **Jupyter** (Microsoft). The terminal alternatives are:

   ```powershell
   code --install-extension ms-python.python
   code --install-extension ms-toolsai.jupyter
   ```

4. In the Explorer, open `notebooks/rtdetr_baseline_colab.ipynb` to inspect/edit it and open this guide alongside it. Save changes before uploading the notebook to Drive or opening it in Colab.
5. To execute with a Colab GPU, upload/open the notebook in Google Colab and select a GPU runtime. Running it in VS Code's local Python kernel will not mount Google Drive or provide Colab's GPU. The local machine can still be used to edit the notebook, review Markdown/CSV outputs, and organize downloaded artifacts.

Do not commit the dataset, Drive credentials, API keys, or large trained weights to GitHub. Commit source code and documentation; keep experiment artifacts in Drive or approved external storage.

The notebook uses the supported Ultralytics RT-DETR Python interface (`RTDETR("rtdetr-l.pt")`) described in the [official RT-DETR documentation](https://docs.ultralytics.com/models/rtdetr). It does not reproduce the 2024 paper's MUNIT, modified YOLOv8, or attention modules.
