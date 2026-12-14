#!/usr/bin/env bash
set -euo pipefail

# One-command reproduction of primary SAP v2, AGA control (M12), and M19 exploratory analyses
# from the de-identified public tables in data/.

OUT="results_reproduced"
rm -rf "$OUT"
mkdir -p "$OUT/tmp_split" "$OUT/consensus" "$OUT/sap_v2" "$OUT/m12_aga" "$OUT/m19" "$OUT/figures"

echo "[1/5] Splitting model_predictions_external.csv by centre for sap_v2_analysis.py..."
python3 -c "
import pandas as pd
df = pd.read_csv('data/model_predictions_external.csv')
df[df['center'] == 'center2'].to_csv('$OUT/tmp_split/pred_center2.csv', index=False)
df[df['center'] == 'EXT01'].to_csv('$OUT/tmp_split/pred_ext01.csv', index=False)
"

echo "[2/5] Rebuilding reference standard (build_consensus.py)..."
python3 code/build_consensus.py \
  --mapping data/image_map.csv \
  --raw data/reader_reads.csv \
  --adj data/adjudicator_reads.csv \
  --out "$OUT/consensus"

echo "[3/5] Running SAP v2 primary and sensitivity analyses (sap_v2_analysis.py)..."
python3 code/sap_v2_analysis.py \
  --reference data/reference_standard.csv \
  --raw data/reader_reads.csv \
  --mapping data/image_map.csv \
  --pred-center2 "$OUT/tmp_split/pred_center2.csv" \
  --pred-ext01 "$OUT/tmp_split/pred_ext01.csv" \
  --out "$OUT/sap_v2" \
  --n-boot 2000 \
  --seed 20261123

echo "[4/5] Running AGA non-AA control analysis (m12_aga_control_analysis.py)..."
python3 code/m12_aga_control_analysis.py \
  --aga-pred data/model_predictions_AGA_control.csv \
  --internal-pred data/model_predictions_internal_test341.csv \
  --internal-index data/internal_test341_case_groups.csv \
  --out "$OUT/m12_aga" \
  --n-boot 2000 \
  --seed 20261125

echo "[5/5] Running M19 local recalibration & supplementary figures..."
python3 code/m19_C_recalibration.py data "$OUT/m19"
python3 code/m19_B_plot_comparison.py data/m19_exploratory "$OUT/figures"
python3 code/m19_C_plot_calibration.py data "$OUT/m19" "$OUT/figures"

echo "ALL REPRODUCTION STEPS COMPLETED SUCCESSFULLY -> $OUT/"
