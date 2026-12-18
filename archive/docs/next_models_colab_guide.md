# Colab Guide: Train YOLOv8l and RT-DETR-l

This guide accompanies [`notebooks/next_models_colab.ipynb`](../notebooks/next_models_colab.ipynb). It is for the next two detector runs: **YOLOv8l** and **RT-DETR-l**. The notebook trains them on the same Clear-weather video-prefix split and evaluates each saved best checkpoint on that split's Clear test list and on the adverse-condition folders.

## Important: what these runs will answer

The existing random-split YOLOv8n checkpoint is not a control model for these clip-level runs. A separate YOLOv8n checkpoint has now been trained on `clear_video_disjoint.yaml` and evaluated on the same Clear test list and adverse-condition folders. Use that checkpoint as the YOLOv8n reference when evaluating other models on these splits. Disclose any differences in image size, optimizer, batch size, software version, and training runtime.

The source dataset defines `Vid_3` as a collection-day ID and `Ca`/`Pr` as opposite driving directions. The local image overlays show the first `Vid_3_Ca` and `Vid_3_Pr` frames on 2022-07-07 at 18:19:59 and 18:21:05. These are distinct directional clips, but the validation and test clips share day and road context. Describe the split as clip-level video-disjoint; do not call it day-, session-, or location-disjoint. A stricter day-level split would require assigning each entire `Vid_1`, `Vid_2`, or `Vid_3` group to a single partition and rerunning training.

## 1. Share the inputs with the teammate

Share only the required Drive folders with edit permission if they need to save outputs there:

- `Potholes_dataset`
- `pothole_project`, including `data_splits/clear_video_disjoint.yaml` and its image lists

The teammate should add shortcuts for the shared folders to their own **My Drive**, or edit the paths in the notebook to match where the shared folders appear. Do not share the whole Drive. Keep the dataset, weights, and private account information out of GitHub.

## 2. Open the notebook and select a GPU

1. Open `notebooks/next_models_colab.ipynb` in Google Colab.
2. Choose **Runtime → Change runtime type → T4 GPU** (or another available GPU), then save/connect.
3. Colab GPU access is subject to account limits and availability. These runs are larger and longer than YOLOv8n. If a GPU is unavailable, stop there; CPU training of these models is not a practical substitute for this experiment.
4. Run cells in order through the GPU and split checks. Do **not** click **Run all**.

## 3. Check the split before training

The notebook expects:

```text
/content/drive/MyDrive/pothole_project/data_splits/clear_video_disjoint.yaml
```

The split inspection cell lists image counts and filename prefixes by partition. Confirm the exact-clip overlap is empty. Do not proceed if the YAML or image-list paths cannot be opened. The expected assignment currently has 667 train, 193 validation, and 192 Clear test images; a different count means the shared split files differ from the recorded manifest. Remember validation and test are from opposite directions on day 3, not independent collection days.

## 4. Train the two models

Run the **Train YOLOv8l** cell, wait for completion, and confirm that `best.pt` and `last.pt` were saved to:

```text
MyDrive/pothole_project/results/video_disjoint_models/yolov8l_video_disjoint/weights/
```

Then run **Train RT-DETR-l** and verify its corresponding output folder. The default notebook settings are 100 epochs, 640-pixel images, batch size 2, seed 42, and Ultralytics' automatic optimizer selection. These are practical shared settings, not an assertion that every optimizer detail matches the earlier YOLOv8n run. If either model runs out of GPU memory, stop; set the same smaller batch size for **both** models and restart both runs if a controlled comparison is needed. Do not silently compare runs made with different image sizes or split files.

The cells use separate run names and will refuse to overwrite an existing run folder. If a session ends partway through training, use the saved `last.pt` resume procedure in the notebook. Do not start a new run with the same name over the existing results.

Colab may disconnect or reclaim a GPU session. Training outputs are directed to Drive so completed files persist. Do not assume an in-memory model or installed package remains after a runtime reset.

## 5. Evaluate and preserve outputs

After both training cells finish, run the evaluation cells. Each `best.pt` is evaluated on:

- `clear_video_disjoint.yaml` with `split='test'` for the held-out Clear video-prefix test list.
- `test_rain_video_disjoint.yaml`, `test_sunset_video_disjoint.yaml`, `test_evening_video_disjoint.yaml`, and `test_night_video_disjoint.yaml`, each with `split='test'`.

The adverse test lists are the supplied complete condition folders. They are not a video-disjoint split within each weather condition and contain temporally related frames. Describe them as condition-folder evaluations and avoid treating every frame as an independent drive.

For each model, the notebook saves actual precision, recall, mAP@0.5, mAP@0.5:0.95, evaluation plots, and a JSON/CSV summary. A summary table is generated from those actual outputs. Prediction examples are optional and are not substitutes for aggregate metrics.

Expected output layout:

```text
MyDrive/pothole_project/results/video_disjoint_models/
  yolov8l_video_disjoint/
  rtdetr_l_video_disjoint/
  evaluations/
    yolov8l/
    rtdetr_l/
  model_metrics.csv
```

Send the project owner the Drive paths and actual output for both model runs, including each run's `args.yaml`, `results.csv`, `weights/best.pt`, `weights/last.pt`, evaluation `metrics.json`, confusion matrix, PR curve, GPU model, and any interruption/resume details. Do not send only a screenshot of the Colab progress bar.

## 6. What not to claim yet

- These runs do not implement MUNIT, DWConv, ADASPP, GAM, CST, or the paper's modified small-object head.
- They do not train or evaluate a weather classifier.
- They do not establish a new method by themselves; they add larger-model results to the project's controlled baseline experiments.
- Describe the current assignment as clip-level video-disjoint; do not claim day-, session-, or location-disjoint evaluation because validation and test both come from day ID 3.
- Do not enter metrics until the evaluation cell has produced them. Empty output fields mean not measured, not zero.

## 7. Research-paper recording

Update `docs/experimental_results.md` only from the actual Colab output. Record model name, pretrained checkpoint, split YAML, image size, batch, epochs, optimizer and learning rate from the saved run configuration, seed, package versions, GPU model, elapsed time, checkpoint paths, and all measured metrics. Use the same split for YOLOv8n, YOLOv8l, and RT-DETR-l before making a three-model comparison. Keep the paper's own metrics separate and clearly attributed if they are discussed elsewhere.
