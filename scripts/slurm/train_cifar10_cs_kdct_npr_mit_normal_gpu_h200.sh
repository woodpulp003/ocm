#!/usr/bin/env bash
# Train NPR K-DCT model (pred_eps_epsc_blockcirc_pretrained) on CIFAR-10 CS.
# Variant: run on mit_normal_gpu with H200.
#
# Usage:
#   sbatch scripts/slurm/train_cifar10_cs_kdct_npr_mit_normal_gpu_h200.sh

#SBATCH --job-name=train_c10cs_kdct_npr_h200
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

OCM_DPM="${OCM_DPM:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${OCM_DPM}"

mkdir -p logs

CONDA_BASE="${CONDA_BASE:-${HOME}/.pyenv/versions/miniconda3-3.10-23.10.0-1}"
MEGAGEM_ENV="${MEGAGEM_ENV:-${CONDA_BASE}/envs/megagem}"
if [[ -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${CONDA_BASE}/etc/profile.d/conda.sh"
  conda activate "${MEGAGEM_ENV}"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  conda activate "${MEGAGEM_ENV}"
elif [[ -d "${MEGAGEM_ENV}/bin" ]]; then
  export PATH="${MEGAGEM_ENV}/bin:${PATH}"
else
  echo "ERROR: could not activate conda env at ${MEGAGEM_ENV}" >&2
  exit 1
fi

export PYTHONUNBUFFERED=1

BASE_CKPT="checkpoints/base/cifar10_cs.pt"
POOL_WS_ROOT="${POOL_WS_ROOT:-/orcd/pool/006/sahil003/workspace}"
BASE_WS="${POOL_WS_ROOT}/kdct_sloan/cifar10_cs/npr"
RUN_ID="${SLURM_JOB_ID:-manual_$(date +%Y%m%d_%H%M%S)}"
WS="${BASE_WS}/runs/${RUN_ID}"
mkdir -p "${WS}"
SEED=1234

echo "Host: $(hostname)"
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

python k_dct/run_train.py \
  --pretrained_path "${BASE_CKPT}" \
  --dataset cifar10 \
  --workspace "${WS}" \
  --method pred_eps_epsc_blockcirc_pretrained \
  --mode blockcirc \
  --schedule cosine_1000 \
  --n_ckpts 50 \
  --seed "${SEED}"

echo "Done. Checkpoints under ${WS}/train/ckpts/"
