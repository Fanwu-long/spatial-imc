#!/bin/bash
#SBATCH -J spatial-imc-ablation
#SBATCH -p Students
#SBATCH --qos=qos_stu_default
#SBATCH --gres=gpu:A100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/spatial-imc-%j.out
#SBATCH -e logs/spatial-imc-%j.err

set -euo pipefail
export PYTHONUNBUFFERED=1
export PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"

ROOT="${ROOT:-$HOME/spatial-imc}"
cd "$ROOT"
mkdir -p logs results

module load miniconda/py312
source "$(conda info --base)/etc/profile.d/conda.sh"
if conda env list | grep -qE '^spatial_imc\s'; then
  conda activate spatial_imc
else
  conda create -n spatial_imc python=3.11 -y
  conda activate spatial_imc
fi

python -m pip install -q -U pip
python -m pip install -q -e ".[vision]"
if ! python -c "import lightglue" 2>/dev/null; then
  python -m pip install -q "git+https://github.com/cvg/LightGlue.git"
fi

echo "HOST=$(hostname) JOB=${SLURM_JOB_ID:-na} DATE=$(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

SCENE_DIR="${SCENE_DIR:-$ROOT/data/sample_scene}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/results/ablation_${SLURM_JOB_ID:-local}}"
MIN_SCORE="${MIN_SCORE:-0.50}"

python -m spatial_imc.cli ablate \
  --scene-dir "$SCENE_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --device cuda \
  --min-score "$MIN_SCORE" \
  --num-threads "${SLURM_CPUS_PER_TASK:-8}"
