# MUNIT Weather Translation: Project Implementation Plan

## Scope and attribution

This project adds a compact PyTorch implementation of the core MUNIT idea: separate content and style encoders, domain-specific decoders, adversarial matching, image reconstruction, and content/style latent reconstruction. It is an educational reimplementation based on Huang et al. (ECCV 2018), not NVIDIA's legacy repository and not an exact reproduction of Jakubec et al. (2024).

The 2024 paper trained MUNIT using BDD100K weather/time domains, then translated Clear pothole images. It also describes external/local weather examples and a Monodepth2 plus physically based rendering path for rain. This project pilot uses the existing adverse pothole clips as unpaired style images to avoid requiring a large BDD100K download. That data-source change must be stated in any report.

References:

- Huang, X., Liu, M.-Y., Belongie, S., & Kautz, J. (2018). *Multimodal Unsupervised Image-to-Image Translation*. ECCV. https://openaccess.thecvf.com/content_ECCV_2018/html/Xun_Huang_Multimodal_Unsupervised_Image-to-Image_ECCV_2018_paper.html
- Jakubec, M., Lieskovská, E., Bučko, B., & Zábovská, K. (2024). *Pothole detection in adverse weather: leveraging synthetic images and attention-based object detection methods*. https://doi.org/10.1007/s11042-024-19723-6
- NVIDIA's original MUNIT repository is licensed CC BY-NC-SA 4.0 and is marked as no longer maintained; this project does not copy its source files. https://github.com/NVlabs/MUNIT

## Leakage-safe pilot split

For an initial Rain pilot:

- **Source domain A:** only the Clear `train` image list from `clear_video_disjoint.yaml` (667 images in the recorded split).
- **Target domain B for MUNIT training:** Rain images with the `Vid_Ca_rain_` prefix.
- **Held-out real Rain evaluation:** Rain images with the `Vid_Pr_rain_` prefix.
- **Synthetic images:** translate Clear training images only. Never translate Clear validation/test images for detector training.
- **Pilot review volume:** begin with the first 100 Clear training images for translation and human review. This is an engineering pilot size, not the paper's data scale. Increase only after inspecting outputs and confirming the label transform.
- Re-evaluate the unmodified YOLOv8n baseline and the MUNIT-augmented YOLOv8n on the exact same held-out `Vid_Pr_rain_` images. The earlier full-folder Rain score remains a separate historical evaluation and is not the matched comparison for this pilot.

The two adverse directional clips share collection context, so this is clip-separated rather than day/location-independent. Once the Rain pilot is inspected, the same design can be repeated for Sunset, Evening, and Night, with each corresponding `Ca` clip used as the style domain and `Pr` clip held for evaluation. If the actual filename inventory does not match these prefixes, stop and audit it instead of changing the split silently.

## Implementation choices for the resource-limited pilot

The Colab pilot uses 256-pixel aspect-preserving letterboxed inputs, batch size 1, base width 32, two content residual blocks, and a short configurable run (default 2,000 updates). These values are chosen for a T4 pilot and differ from the paper's reported 640 shortest-side resize, batch size 4, and 300,000 MUNIT iterations. Results must be called a project-specific MUNIT reimplementation/pilot, not an exact paper reproduction.

The generator uses the standard MUNIT pattern: content/style factorization, AdaIN in the decoder, sampled target-domain style codes, two discriminators with multiple scales, least-squares GAN loss, image reconstruction, and latent content/style reconstruction. The least-squares GAN objective and compact widths are explicit implementation choices.

## Label handling and human review

The translator letterboxes each Clear training image and maps its YOLO boxes through the same resize/padding transform. MUNIT is trained to preserve semantic content, but generated images can still move, erase, or invent potholes. Therefore:

1. Every translated image and provisional label is recorded in `review_manifest.csv` with `review_status=pending`.
2. A person must inspect each candidate against its original image and overlayed box.
3. Set only visually acceptable rows to `accepted`; mark failures `rejected`.
4. The data preparation script refuses to build an augmented YOLO YAML when there are no accepted images and can refuse pending rows.
5. Validation and test images remain the original real images and are never used as MUNIT source content or style targets in this pilot.

Report how many candidates were generated, accepted, and rejected. Do not assume all generated images are label-preserving.

## Run outputs to preserve

For each target condition, preserve:

- MUNIT config and checkpoint (`checkpoint_latest.pt`), training loss CSV, and GPU/runtime details.
- Source and target domain image lists/prefix filters and split manifest.
- Translation config, checkpoint SHA-256, per-image style seeds, and review manifest.
- Accepted synthetic image/label pairs and the augmented YOLO train-list/YAML.
- YOLO baseline and augmented-model logs, best/last weights, validation/test metrics, plots, and prediction examples.

No MUNIT training or YOLO augmentation result is claimed until it is run in Colab and actual logs/checkpoints are saved.
