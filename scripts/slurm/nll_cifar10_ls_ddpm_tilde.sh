#!/usr/bin/env bash
# DDPM with tilde-beta reverse variance (rev_var_type=small). CIFAR-10 LS, NLL / bpd vs K.
#
# Usage (from repo root, or set OCM_DPM below):
#   sbatch scripts/slurm/nll_cifar10_ls_ddpm_tilde.sh
#
# Adjust account/partition if your Slurm site differs.

#SBATCH --job-name=nll_c10ls_tilde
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

# Repo root: submit from OCM_DPM, or export OCM_DPM before sbatch
OCM_DPM="${OCM_DPM:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}}"
cd "${OCM_DPM}"

mkdir -p logs workspace/table3_cifarls_nll

# Conda env: use full path so batch jobs find megagem (login-node conda init is not loaded).
# Override: export MEGAGEM_ENV=... and/or CONDA_BASE=... before sbatch.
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
CKPT="checkpoints/base/cifar10_ls.pt"
SEED=1234

echo "Host: $(hostname)"
echo "CUDA: ${CUDA_VISIBLE_DEVICES:-}"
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
    --method pred_eps \
    --rev_var_type small \
    --seed "${SEED}" \
    --description "cifarls_ddpm_tilde_K${K}_s${SEED}"
done

echo "Done. Logs and .pth under ${WS}/evaluate/evaluator/nll/best/"
