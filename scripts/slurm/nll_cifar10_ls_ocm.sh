#!/usr/bin/env bash
# OCM-DDPM (pred_eps_hes_pretrained, rev_var_type=optimal). CIFAR-10 LS, NLL / bpd vs K.
#
# Usage:
#   sbatch scripts/slurm/nll_cifar10_ls_ocm.sh

#SBATCH --job-name=nll_c10ls_ocm
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=6:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

OCM_DPM="${OCM_DPM:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${OCM_DPM}"

mkdir -p logs workspace/table3_cifarls_nll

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

WS="workspace/table3_cifarls_nll"
CKPT="checkpoints/ocm/ocm_ckpts/cifar10_ls/cifar10_ema_eps_hes.pth"
SEED=1234

echo "Host: $(hostname)"
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

for K in 10 25 50 100 200 1000; do
  echo "========== K=${K} =========="
  python run_eval.py \
    --pretrained_path "${CKPT}" \
    --dataset cifar10 \
    --workspace "${WS}" \
    --phase nll4test \
    --sample_steps "${K}" \
    --batch_size 500 \
    --method pred_eps_hes_pretrained \
    --rev_var_type optimal \
    --seed "${SEED}" \
    --description "cifarls_ocm_optimal_K${K}_s${SEED}"
done

echo "Done. Logs and .pth under ${WS}/evaluate/evaluator/nll/best/"
