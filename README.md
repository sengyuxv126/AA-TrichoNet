# AA-TrichoNet: Multicentre External Validation of Trichoscopic Sign Recognition in Alopecia Areata

Public de-identified analysis dataset and reproduction code accompanying the manuscript:

> **AA-TrichoNet, a frozen deep learning model for trichoscopic sign recognition in alopecia areata: multicentre external validation against blinded expert consensus**

## Data and Model Availability

- **De-identified reader answers, reference standard, model predictions, and analysis code** are openly provided in this repository.
- **Model weights** (`AA-TrichoNet`, ConvNeXt-Tiny backbone) are available from the corresponding author upon reasonable academic request.
- **Trichoscopic images** and clinical records are **not** publicly shared for patient privacy protection.

## Repository Contents

### `data/` (De-identified Tabular Data)
All identifiers are anonymous study codes; no patient names, dates of birth, medical record numbers, submission timestamps, free-text notes, or raw images are included.

| File | Rows | Description |
|---|---:|---|
| `image_map.csv` | 870 | Mapping between `blind_id`, `center`, anonymous `case_id`, `image_id`, and 40 hidden repeat markers (`is_repeat`, `repeat_of`). |
| `reader_reads.csv` | 3,400 | Independent blinded reads by two specialist dermatologists (`R1`, `R2`; 870 each including 40 hidden repeats) and 10 medical students (`S01`–`S10`; 166 each). |
| `adjudicator_reads.csv` | 514 | Blinded third-expert adjudication reads for all images with any disagreement, "cannot judge", or unreadable rating. |
| `reference_standard.csv` | 830 | Final locked reference standard (majority rule across 3 experts) for Centre 2 (n = 624) and Centre 3 / EXT01 (n = 206). |
| `model_predictions_external.csv` | 830 | Frozen `AA-TrichoNet` probabilities for the 830 external index images. |
| `model_predictions_internal_test341.csv` | 341 | Frozen `AA-TrichoNet` probabilities, box-derived labels, and physician consensus labels for the internal test set (`initial240` and `remaining101`). |
| `internal_test341_case_groups.csv` | 341 | Anonymous patient cluster IDs (`DEVPxxxx`) for patient-clustered bootstrap on the internal test set. |
| `model_predictions_AGA_control.csv` | 250 | Frozen `AA-TrichoNet` probabilities for 250 androgenetic alopecia (AGA) non-AA control images (123 anonymous cases). |
| `m19_exploratory/` | — | Post hoc exploratory M19 outputs: frozen `PanDerm-base` and `PanDerm-Large` linear-probe predictions (external & AGA), unified comparison tables (`M19_comparison.csv`, `M19_paired_differences.csv`, `M19_AGA_comparison.csv`), and local recalibration summary (`M19_recalibration.csv`). |

**Label coding:**
- Image quality: `1` = good, `2` = fair, `3` = unreadable.
- Signs (`black_dots`, `broken_hairs`, `yellow_dots`): `1` = present, `0` = absent, `9` = cannot judge / unresolved.
- Frozen validation-derived thresholds for `AA-TrichoNet`: `black_dots` = `0.3139805495738983`, `broken_hairs` = `0.14520634710788727`, `yellow_dots` = `0.09493124485015869`.
- *Note on `vascular_sign_score`:* The frozen 4-head architecture outputs a fourth probability (`vascular_sign_score`), which was dropped from external reader validation in SAP v2 amendment M1 and is retained only for schema completeness.

### `code/` (Analysis & Figure Reproduction)
- `build_consensus.py` — Rebuilds the 830-image reference standard from blinded reader and adjudicator CSVs.
- `sap_v2_analysis.py` — Reproduces all primary and sensitivity tables (`T0`, `T2`, `T3`, `T4`, `T5`, `S1`, `S2`, `S3`; 2,000 case-level bootstraps, seed `20261123`).
- `m12_aga_control_analysis.py` — Reproduces AGA non-AA control positive rates and AA vs AGA discrimination (seed `20261125`).
- `m19_C_recalibration.py` — Reproduces post hoc local logistic recalibration (`n_cal = 100` and `50`, 200 splits, seed `20261214`).
- `make_figures_2_4.py`, `m19_B_plot_comparison.py`, `m19_C_plot_calibration.py` — Reproduce manuscript and supplementary figures.
- `external_inference_locked.py`, `rebuild_image_level_labels.py` — Locked inference and development label-rebuilding scripts (require private images/weights to execute).

## Quick Reproduction

```bash
pip install -r requirements.txt
bash reproduce_all.sh
```

All outputs will be written to `results_reproduced/` without modifying `data/`. File integrity can be verified with:

```bash
shasum -a 256 -c SHA256SUMS.txt
```

## License

- Source code (`code/`, `reproduce_all.sh`): **MIT License**
- De-identified tables (`data/`): **CC BY 4.0**
