# Prepare the supplied pothole dataset in Colab

## Audit findings

The local `Potholes_dataset` folder has five flat condition folders, each with JPG images and adjacent YOLO TXT labels:

| Condition | Images | Empty labels | Pothole boxes (class 0) | Manhole boxes (class 1) |
|---|---:|---:|---:|---:|
| Clear weather | 1,052 | 216 | 1,896 | 232 |
| Rain | 286 | 94 | 400 | 75 |
| Sunset | 201 | 45 | 364 | 40 |
| Evening | 250 | 80 | 286 | 53 |
| Night | 310 | 154 | 220 | 42 |
| **Total** | **2,099** | **589** | **3,166** | **442** |

The label format is `class_id x_center y_center width height`, with normalized coordinates. Empty TXT files are valid negative examples. Preserve both class IDs: `0 = pothole`, `1 = manhole cover`.

All condition image counts agree with the dataset table in the cited paper. However, the local Rain annotations contain 400 class-0 boxes, while the paper reports 383; class 1 matches at 75. This is a dataset-version/annotation discrepancy. Do not edit the labels to force the paper's count; record the supplied archive and this difference in the experiment report.

Clear images include adjacent frames from six video prefixes. The helper uses a reproducible image-level 70/15/15 split by default, which may place nearby frames in train, validation, and test. It records any such prefix overlap. Treat this as a limitation and do not describe the split as video-independent.

## Upload and prepare in Google Drive

1. Upload the whole `Potholes_dataset` folder to `MyDrive` in Google Drive. Keep the five condition folders inside it. Do not upload it to GitHub.
2. Open `notebooks/pothole_detection.ipynb` in Google Colab and connect a GPU runtime (**Runtime → Change runtime type → T4 GPU**, if available).
3. Run the notebook's dependency installation and Drive mount cells. When asked, authorize Drive access.
4. Clone/download this repository into `/content/Pothole-Detection` if the notebook has not already done so.
5. In a Colab cell, run:

   ```bash
   !python /content/Pothole-Detection/src/prepare_dataset.py \
     --dataset-root "/content/drive/MyDrive/Potholes_dataset" \
     --output-dir "/content/drive/MyDrive/pothole_project/data_splits" \
     --seed 42
   ```

   The helper validates every label, leaves the source images and labels untouched, writes absolute-path image lists/YAML files and a JSON manifest. It writes both the original seeded image-level 70/15/15 split and an additional clip-level split. The clip-level split assigns each directional filename prefix to exactly one of train, validation, or test; with only six clips, its fractions differ from 70/15/15. The source dataset uses `day_ID` for collection day and `Ca`/`Pr` for opposite directions. The current assignment keeps clips separate but puts `Vid_3_Ca` in validation and `Vid_3_Pr` in test, so validation and test still share collection day and road context. Rain, sunset, evening, and night remain condition-folder test sets, not sequence-independent weather splits.

6. In the notebook's **Select dataset and check GPU** cell, set:

   ```python
   DATA_YAML = '/content/drive/MyDrive/pothole_project/data_splits/clear_weather.yaml'
   OUTPUT_DIR = '/content/drive/MyDrive/pothole_project/results'
   ```

7. Run dataset inspection and preview cells. Confirm the displayed boxes align with the road damage/manhole annotations, and confirm `torch.cuda.is_available()` is `True` before training.
8. Train the baseline. This trains on clear-weather images. Then evaluate the saved `best.pt` separately using `test_rain.yaml`, `test_sunset.yaml`, `test_evening.yaml`, and `test_night.yaml` to report adverse-condition performance. Keep the clear test set and adverse test sets distinct.

To evaluate a condition with the notebook's Ultralytics model object after training:

```python
condition_yaml = '/content/drive/MyDrive/pothole_project/data_splits/test_rain.yaml'
rain_metrics = best_model.val(data=condition_yaml, split='test', imgsz=IMAGE_SIZE,
                              batch=BATCH_SIZE, device=DEVICE, project=OUTPUT_DIR,
                              name='eval_rain', plots=True)
```

Repeat with `test_sunset.yaml`, `test_evening.yaml`, and `test_night.yaml`. These are evaluation runs, not additional training. Save the returned metric values from the actual run; do not copy the published paper's values into the experiment results.

## Local inspection

The dataset and split helper have been audited statically. This machine currently cannot launch a working Python interpreter, and no NVIDIA GPU has been verified, so the helper and training have not been executed locally. Run the command above in Colab to perform the runtime validation before training.
