#!/bin/bash
# Stage 2: 6-class CONCAT full for SEED 43-46. Loads that seed's 6-class head.
#   SEED=43 sbatch --dependency=afterok:HEAD --exclude=ragpu004,ragpu005,ragpu007 \
#     multisenge_utae/train_cmu_utae_c6_full_seed.sbatch
#SBATCH -J u6f_seed
#SBATCH -N 1
#SBATCH -n 4
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -t 24:00:00
#SBATCH -o /home/rihak_iitp/MTP/earth2/multisenge_utae/artifacts/slurm-cmu-utae-c6-full-seed-%j.out
#SBATCH -e /home/rihak_iitp/MTP/earth2/multisenge_utae/artifacts/slurm-cmu-utae-c6-full-seed-%j.err

set -eo pipefail
cd /home/rihak_iitp/MTP/earth2
if [[ -z "${SEED:-}" || "$SEED" == "42" ]]; then
  echo "set SEED to 43-46; seed 42 stays in cmu_utae_c6_full_v0"
  exit 1
fi
HEAD="${HEAD:-multisenge_utae/checkpoints/cmu_utae_c6_head_s${SEED}_v0/best.pt}"
OUT="multisenge_utae/checkpoints/cmu_utae_c6_full_s${SEED}_v0"
mkdir -p multisenge_utae/artifacts "$OUT"
if [[ ! -f "$HEAD" ]]; then
  echo "missing head ckpt: $HEAD"
  exit 1
fi
if [[ -f "$OUT/last.pt" ]]; then
  echo "refusing to overwrite $OUT/last.pt"
  exit 1
fi

module purge
module load MLDL/Pytorch-gpu
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

python -m multisenge_utae.train_cmu_vit \
  --index multisenge_seg/artifacts/patch_index.json \
  --data-root LULCDial-s1/data/lulcdial_s1/ai4lcc/multisenge \
  --num-classes 6 \
  --mode full \
  --fusion concat \
  --student utae \
  --activation relu \
  --seed "$SEED" \
  --init-ckpt "$HEAD" \
  --epochs 80 \
  --batch-size 2 \
  --workers 2 \
  --patience 20 \
  --out-dir "$OUT"

python -m multisenge_utae.plot_history \
  "$OUT/history.json" \
  --title "CMU U-TAE SAR P5 full ReLU seed ${SEED} (6-class)" \
  || echo "plot skipped"
