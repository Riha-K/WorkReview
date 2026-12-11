#!/bin/bash
# 31UEQ test for a 6-class seed head or full. Set SEED and STEP=head|full.
#   SEED=43 STEP=full sbatch --dependency=afterok:FULL --exclude=ragpu004,ragpu005,ragpu007 \
#     multisenge_utae/eval_cmu_utae_c6_seed.sbatch
#SBATCH -J u6e_seed
#SBATCH -N 1
#SBATCH -n 2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -o /home/rihak_iitp/MTP/earth2/multisenge_utae/artifacts/slurm-cmu-utae-c6-seed-eval-%j.out
#SBATCH -e /home/rihak_iitp/MTP/earth2/multisenge_utae/artifacts/slurm-cmu-utae-c6-seed-eval-%j.err

set -eo pipefail
cd /home/rihak_iitp/MTP/earth2
if [[ -z "${SEED:-}" || "$SEED" == "42" ]]; then
  echo "set SEED to 43-46; seed 42 stays in cmu_utae_c6_full_v0"
  exit 1
fi
STEP="${STEP:-full}"
if [[ "$STEP" != "head" && "$STEP" != "full" ]]; then
  echo "STEP must be head or full"
  exit 1
fi
CKPT="${CKPT:-multisenge_utae/checkpoints/cmu_utae_c6_${STEP}_s${SEED}_v0/best.pt}"
OUT="${OUT:-multisenge_utae/results/concat_utae/cmu_utae_c6_${STEP}_s${SEED}_v0}"
mkdir -p multisenge_utae/artifacts "$OUT"
if [[ ! -f "$CKPT" ]]; then
  echo "missing checkpoint: $CKPT"
  exit 1
fi

module purge
module load MLDL/Pytorch-gpu
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

echo "eval CKPT=${CKPT}"
echo "eval OUT=${OUT}"

python -m multisenge_utae.train_cmu_vit \
  --index multisenge_seg/artifacts/patch_index.json \
  --data-root LULCDial-s1/data/lulcdial_s1/ai4lcc/multisenge \
  --eval-ckpt "$CKPT" \
  --eval-split test \
  --num-classes 6 \
  --fusion concat \
  --student utae \
  --activation relu \
  --batch-size 2 \
  --workers 2 \
  --out-dir "$OUT"

python -m multisenge_utae.export_notes \
  --metrics "${OUT}/test_metrics.json" \
  --num-classes 6 \
  --title "CMU U-TAE concat ${STEP} ReLU seed ${SEED} (6-class, 31UEQ)" \
  --out "${OUT}/test_metrics.md"
