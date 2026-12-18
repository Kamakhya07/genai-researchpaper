# Road Defect Detection: YOLOv8n vs. RT-DETR-L

A comparative computer-vision study of pothole and manhole-cover detection under clear, rain, sunset, evening, and night conditions.

## Project overview

This project compares two object-detection models:

- **YOLOv8n** — a lightweight YOLO detector.
- **RT-DETR-L** — a transformer-based real-time object detector.

Both models were trained using clear-weather images and evaluated across five environmental conditions. The study examines cross-condition generalisation: how well models trained in clear weather perform on images captured in different conditions.

## Research team

| Name | PRN | Affiliation |
|---|---|---|
| Kamakhya Kanzade | 202401110016 | MIT Academy of Engineering, Alandi, Pune |
| Sanika Jaind | 202401110032 | MIT Academy of Engineering, Alandi, Pune |
| Swetha Manoj | 202401110049 | MIT Academy of Engineering, Alandi, Pune |

Department of Computer Science and Engineering — Artificial Intelligence and Machine Learning (CSE-AIML).

## Dataset

The project uses the **Potholes dataset with YOLO annotations**, hosted on Figshare:
https://figshare.com/articles/figure/Potholes_dataset_with_YOLO_annotations/21214400/3

- **Original image resolution:** 1920 × 1080
- **Experimental cohort:** 2,099 images
- **Class 0:** Pothole
- **Class 1:** Manhole cover

### Environmental-condition distribution

| Condition | Images |
|---|---:|
| Clear | 1,052 |
| Rain | 286 |
| Sunset | 201 |
| Evening | 250 |
| Night | 310 |
| **Total** | **2,099** |

Ten Evening images from the broader dataset were excluded from the experimental cohort.

## Data split and evaluation protocol

| Clear-weather split | Images |
|---|---:|
| Training | 736 |
| Validation | 158 |
| Test | 158 |

Both models used the same clear-weather training and validation split. The selected checkpoints were evaluated on the clear-weather test set and on Rain, Sunset, Evening, and Night groups. No additional adverse-weather training or fine-tuning was performed for these evaluations.

## Methodology

1. Prepare the YOLO-format dataset and class configuration.
2. Train YOLOv8n and RT-DETR-L on the clear-weather training subset.
3. Validate using the clear-weather validation subset.
4. Evaluate the selected checkpoints across all five conditions.
5. Compare Precision, Recall, mAP@0.5, and mAP@0.5:0.95.

## Training configurations

| Setting | YOLOv8n | RT-DETR-L |
|---|---|---|
| Initial weights | `yolov8n.pt` | `rtdetr-l.pt` |
| Epochs | 100 | 100 |
| Input size | 640 × 640 | 640 × 640 |
| Batch size | 16 | 2 |
| Optimizer | AdamW | Ultralytics auto-selected AdamW |
| Initial learning rate | 0.01 | 0.01 |
| Hardware | NVIDIA Tesla T4 | NVIDIA Tesla T4 |
| Framework | Ultralytics 8.4.239 | Ultralytics 8.4.239 |

> **Reproducibility note:** Batch sizes differ between the model runs. The models use the same dataset split and evaluation conditions, but their training configurations are not identical in every respect.

## Results

### mAP@0.5 comparison (YOLOv8n vs. RT-DETR-L)

| Condition | Images | YOLOv8n mAP@0.5 | RT-DETR-L mAP@0.5 |
|---|---:|---:|---:|
| Clear (held-out test) | 158 | 60.50% | 74.10% |
| Rain | 286 | 28.20% | 42.50% |
| Sunset | 201 | 26.03% | 59.30% |
| Evening | 250 | 36.94% | 59.20% |
| Night | 310 | 23.73% | 27.60% |

RT-DETR-L achieved higher mAP@0.5 than YOLOv8n in all five reported evaluation conditions. Both models showed lower performance in adverse conditions than in clear weather. These are descriptive results; no statistical significance test is reported.

### Detailed YOLOv8n metrics (image-random Clear baseline)

| Condition | Images | Objects | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Clear (held-out test) | 158 | 352 | 74.14% | 55.23% | 60.50% | 26.79% |
| Rain | 286 | 475 | 40.69% | 30.88% | 28.21% | 11.28% |
| Sunset | 201 | 404 | 50.20% | 32.03% | 26.03% | 8.84% |
| Evening | 250 | 339 | 59.91% | 34.34% | 36.94% | 13.95% |
| Night | 310 | 262 | 47.20% | 25.82% | 23.73% | 6.20% |

Full per-class breakdowns and logs are recorded in [docs/experimental_results.md](docs/experimental_results.md) and [docs/experimental_metrics.csv](docs/experimental_metrics.csv).

### Additional YOLOv8n video-disjoint experiment

A separate filename-prefix clip-disjoint evaluation (667 train / 193 validation / 192 Clear test images, Ultralytics 8.4.242) was conducted for YOLOv8n only:

| Metric | Result |
|---|---:|
| Test images | 192 |
| Precision | 47.59% |
| Recall | 36.15% |
| mAP@0.5 | 36.42% |
| mAP@0.5:0.95 | 13.45% |

This experiment was not conducted for RT-DETR-L and is not a direct video-disjoint comparison between the two models.

### Key observations

- RT-DETR-L recorded higher mAP@0.5 than YOLOv8n across all five standard evaluation conditions.
- Nighttime was challenging for both detectors.
- Clear-weather-only training did not fully transfer to adverse weather and lighting conditions.
- The separate video-disjoint result provides an additional generalisation check for YOLOv8n.

## Repository structure

```text
genai-researchpaper/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── pothole_detection.ipynb              # YOLOv8n training and evaluation
│   ├── rtdetr_baseline_colab.ipynb          # RT-DETR-L training and evaluation
│   └── rtdetr_video_disjoint_colab.ipynb    # Video-disjoint experiment notebook
├── src/
│   ├── dataset.py
│   ├── environment_check.py
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── docs/
│   ├── experimental_results.md
│   ├── experimental_metrics.csv
│   ├── model_runbook.md
│   ├── rtdetr_baseline_colab_guide.md
│   ├── rtdetr_video_disjoint_colab_guide.md
│   ├── dataset_audit.md
│   └── dataset_colab_steps.md
├── graphs/
├── models/
├── results/
└── archive/                           # Earlier drafts, MUNIT pilot, and extra notebooks
```

Large datasets, model checkpoints, and private credentials are excluded from Git via `.gitignore`.

## Environment and dependencies

The experiments were run in Google Colab using an NVIDIA Tesla T4 GPU and the Ultralytics framework. A typical environment may require:

```bash
pip install -r requirements.txt
```

Or:

```bash
pip install ultralytics opencv-python matplotlib pandas pyyaml
```

Record the exact Python, PyTorch, CUDA, and Ultralytics versions used in your final environment. The standard baseline runs used Ultralytics `8.4.239`.

## Running the project

1. Clone or download this repository.
2. Open the relevant notebook in Google Colab (`notebooks/pothole_detection.ipynb` for YOLOv8n or `notebooks/rtdetr_baseline_colab.ipynb` for RT-DETR-L).
3. Download the Figshare dataset and arrange images and YOLO labels according to the dataset YAML configuration.
4. Update dataset paths in the YAML file.
5. Run the training cells for the required model.
6. Evaluate the trained checkpoint on each environmental-condition subset.
7. Review the generated metrics and detection visualisations.

See [docs/model_runbook.md](docs/model_runbook.md) for detailed Colab execution steps. Model checkpoints and the full dataset are not included in this repository.

## Limitations

- The standard comparison trains both models using clear-weather images only.
- Batch sizes differ between the model configurations (`16` for YOLOv8n vs. `2` for RT-DETR-L).
- No statistical significance testing or confidence intervals are reported.
- The video-disjoint experiment was performed for YOLOv8n only.
- Further testing on independent roads, locations, cameras, and weather conditions is needed before real-world deployment.

## Future work

- Train and evaluate using balanced data from multiple weather and lighting conditions.
- Expand video-disjoint evaluation to both models.
- Test on additional roads, locations, and camera sources.
- Analyse class-wise performance and false-positive/false-negative cases.
- Investigate inference speed, memory use, and edge-device deployment.

## Dataset citation and acknowledgement

Please cite and acknowledge the Figshare dataset according to its published record:

> Potholes dataset with YOLO annotations. Figshare, version 3. https://doi.org/10.6084/m9.figshare.21214400.v3

Check the dataset record for its applicable licence and reuse conditions.

## License

This project code is provided under the MIT License (see [LICENSE](LICENSE)). That license does not grant rights to third-party datasets or pretrained weights.

## Authors

**Kamakhya Kanzade · Sanika Jaind · Swetha Manoj**  
MIT Academy of Engineering, Alandi, Pune, India
