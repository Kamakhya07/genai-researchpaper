# Local dataset audit

Audit date: 2026-12-15 (read-only inventory and annotation checks)

Dataset folder: `Potholes_dataset/` at the workspace root. Source images and labels were not changed.

## Layout and format

- Five flat condition folders: `Clear_weather`, `Rain`, `Sunset`, `Evening`, and `Night`.
- Each image is a `.jpg` with an adjacent same-basename `.txt` annotation file.
- Sample rows use YOLO detection format: `class_id x_center y_center width height`, with normalized numeric coordinates.
- Classes align with the paper's ordering/counts in four conditions: ID 0 is pothole and ID 1 is manhole cover.
- Sample images are 1920×1080 road-camera frames. The data contains consecutive video frames; filenames encode video prefix and frame index.
- Blank label files occur in all condition folders and are valid negative images, not missing labels.
- Total: 2,099 JPGs and 2,099 corresponding text labels. JPEGs occupy approximately 0.97 GiB.

## Counts found locally

| Condition | Images | Empty labels | ID 0 boxes | ID 1 boxes | Total boxes | Distinct video prefixes |
|---|---:|---:|---:|---:|---:|---:|
| Clear weather | 1,052 | 216 | 1,896 | 232 | 2,128 | 6 |
| Rain | 286 | 94 | 400 | 75 | 475 | 2 |
| Sunset | 201 | 45 | 364 | 40 | 404 | 2 |
| Evening | 250 | 80 | 286 | 53 | 339 | 2 |
| Night | 310 | 154 | 220 | 42 | 262 | 2 |
| **Total** | **2,099** | **589** | **3,166** | **442** | **3,608** | — |

The annotation audit found no malformed rows or non-finite/out-of-range normalized values. All class IDs observed were 0 or 1.

## Difference from the paper's published dataset table

All five image totals and four condition box totals match the original dataset paper's table. Rain differs: this local copy has 400 ID-0 boxes (475 total) while the published table reports 383 potholes and 458 total instances. The 17-box difference is present in the local label files and was independently counted with a second parser. It may reflect an annotation revision or a dataset-version difference; it has not been resolved. No annotations were removed or rewritten.

The 2024 paper uses this dataset and reports the same image totals. For any comparison, disclose the observed rain-label discrepancy and compare using the local labels actually evaluated.

## Split caution

The clear images come from six directional video clips grouped under three day IDs; each adverse condition has two clips. A frame-level random split can place neighboring frames from the same sequence in train, validation, and test. A project-specific clip-level split has now been trained and evaluated. It assigns days 1 and 2 clips to training, day 3 forward (`Ca`) to validation, and day 3 reverse (`Pr`) to test. The source paper defines `Ca`/`Pr` as opposite directions and `day_ID` as collection day. Thus, clips do not cross partitions, but validation and test share day 3 and the same road context; this is not day/session/location-disjoint. The original paper's exact split list is unavailable.

## Not yet checked

- The source archive's license/terms were not independently inspected from the local folder.
- Every image was not decoded to check for corruption; the visual inspection covered representative clear and night samples.
- No data split, YAML, training run, checkpoint, or metric has been generated from this folder yet.
