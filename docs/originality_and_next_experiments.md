# Originality plan and next experiments

## What makes the work distinct

The completed YOLOv8n run is a baseline and is not, by itself, a new detector. A similarity score is not a measure of research novelty. Turnitin describes its Similarity Report as a summary of matching text; it does not decide whether plagiarism occurred. IEEE peer review considers originality, study validity, data interpretation, and whether the work advances the field. Cite sources, write the analysis in the team's own words, and report the actual experiments rather than trying to rewrite text to evade matching.

## Proposed research question

**How do clear-weather YOLOv8n results change when directional video clips are separated between training, validation, and test, and what remains uncertain when validation and test share a collection day and road context?**

This follow-up has been run using a deterministic clip-level split from the clear-weather filename prefixes. It records the clip groups and actual split sizes because six directional clips cannot produce an exact 70/15/15 group split. The source convention shows `Ca` and `Pr` are opposite directions for the same day ID, so validation and test share day and road context. This is clip-disjoint, not day/session/location-disjoint. The existing image-random experiment remains a separate baseline protocol.

## Experimental path

1. **Completed:** train YOLOv8n on the clip-level split and evaluate on Clear test images.
2. **Completed:** evaluate that checkpoint on Rain, Sunset, Evening, and Night condition folders.
3. **Completed:** report split group IDs, counts, condition metrics, and selected qualitative errors; retain the shared-day caveat and do not claim a causal effect from changing the split because training details/software also differ.
4. Repeat promising runs with multiple seeds and summarize variability before making strong performance claims.
5. After the stricter evaluation is established, reproduce selected paper components (MUNIT augmentation and modified YOLO blocks) as separate, documented ablations. Keep every model and setting labeled accurately.

## Possible original extension

The next useful validation is a day-grouped evaluation, if the team can accept much smaller training data, followed by one clearly specified weather-augmentation or architecture intervention evaluated under the same grouping. Document the transformation, data source, and label handling. A literature review is still required to establish whether a proposed combination is new; do not claim novelty until that review is complete.

## Similarity and attribution

- Describe the 2024 paper's MUNIT, YOLOv8l/RT-DETR-l, and ADASPP/GAM/CST/DWConv methods as the authors' methods, with citations.
- Clearly label our standard YOLOv8n baseline and any later reproduction or project-specific change.
- Cite the dataset and software/pretrained weights; do not reuse paper figures, prose, or reported results as our own.
- Review Turnitin matches for attribution and common technical wording with the instructor. Do not target a particular percentage; a low score alone does not establish originality.

References: [IEEE peer-review criteria](https://journals.ieeeauthorcenter.ieee.org/submit-your-article-for-peer-review/about-the-peer-review-process/), [Turnitin explanation of similarity reports](https://helpcenter.turnitin.com/hc/en-us/articles/27811925295501-Does-Turnitin-check-for-plagiarism-and-what-is-a-good-Similarity-score), [cited 2024 paper](https://doi.org/10.1007/s11042-024-19723-6).
