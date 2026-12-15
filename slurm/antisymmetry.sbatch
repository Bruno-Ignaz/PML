#!/bin/bash
#SBATCH --job-name=anti_ablation
#SBATCH --partition=gpu-teaching-2d
#SBATCH --array=0-5%5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/anti_%A_%a.out
#SBATCH --error=slurm_logs/anti_%A_%a.err

# Anti-Symmetrie-Ablation (Paper Tabelle 1) auf dem HPC-Cluster Hydra.
#
# Start aller Ablationsläufe als Slurm Array Job:
#   sbatch slurm/antisymmetry.sbatch
#
# Start eines einzelnen Laufs (z. B. anti_rep0.0):
#   sbatch slurm/antisymmetry.sbatch anti_rep0.0
#   ODER:
#   sbatch --array=5 slurm/antisymmetry.sbatch
#
# Zusätzliche Argumente (z. B. --checkpointing):
#   sbatch slurm/antisymmetry.sbatch --checkpointing

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
RUNS_DIR="${RUNS_DIR:-runs}"
mkdir -p slurm_logs "$RUNS_DIR" data

# Ablation matrix definition
RUN_NAMES=(anti_base anti_attr1.5 anti_rep1.5 anti_attr2.0 anti_rep2.0 anti_rep0.0)
ATTR_SCALES=(1.0     1.5          1.0         2.0          1.0         1.0)
REPL_SCALES=(1.0     1.0          1.5         1.0          2.0         0.0)

# Resolve run from command line argument OR Slurm array task ID
SELECTED_NAME=""
EXTRA_ARGS=()

for arg in "$@"; do
    case "$arg" in
        anti_base|anti_attr1.5|anti_rep1.5|anti_attr2.0|anti_rep2.0|anti_rep0.0)
            SELECTED_NAME="$arg"
            ;;
        anti_rep0)
            SELECTED_NAME="anti_rep0.0"
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

if [[ -n "$SELECTED_NAME" ]]; then
    for i in "${!RUN_NAMES[@]}"; do
        if [[ "${RUN_NAMES[$i]}" == "$SELECTED_NAME" ]]; then
            TASK_INDEX=$i
            break
        fi
    done
elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    TASK_INDEX="$SLURM_ARRAY_TASK_ID"
else
    TASK_INDEX=0
fi

NAME="${RUN_NAMES[$TASK_INDEX]}"
A="${ATTR_SCALES[$TASK_INDEX]}"
R="${REPL_SCALES[$TASK_INDEX]}"
OUT_DIR="$RUNS_DIR/$NAME"

echo "=================================================="
echo "Anti-Symmetry Ablation Run: $NAME"
echo "Parameters: Attraction (A) = $A, Repulsion (R) = $R"
echo "Output Directory: $OUT_DIR"
echo "Node: $(hostname), Date: $(date)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'Unknown')"
echo "=================================================="

# Environment selection
if [[ -n "${SIF:-}" ]] && [[ -f "$SIF" ]]; then
    RUNNER=(apptainer exec --nv --bind "$PWD:$PWD" --pwd "$PWD" "$SIF" python3)
elif [[ -n "${PYTHON:-}" ]]; then
    RUNNER=("$PYTHON")
elif [[ -x ".venv/bin/python" ]]; then
    RUNNER=(".venv/bin/python")
elif [[ -x "$PWD/.venv/bin/python" ]]; then
    RUNNER=("$PWD/.venv/bin/python")
elif command -v python3 &>/dev/null; then
    RUNNER=("python3")
else
    RUNNER=("python")
fi

if [[ ! -x "${RUNNER[0]}" ]] && ! command -v "${RUNNER[0]}" &>/dev/null; then
    echo "Error: Python interpreter '${RUNNER[0]}' not found." >&2
    echo "Run 'uv sync' in $PWD on the login node first to set up .venv." >&2
    exit 1
fi

if ! "${RUNNER[@]}" -c "import torch, timm" &>/dev/null; then
    echo "Error: Python environment '${RUNNER[*]}' is missing required packages (torch, timm)." >&2
    echo "Run 'uv sync' in $PWD on the login node first to install dependencies." >&2
    exit 1
fi

# Pin model cache locations so compute nodes reuse cached weights
export TORCH_HOME="${TORCH_HOME:-$PWD/.cache/torch}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"

# Check reference detector weights
DETECTOR="inception-2015-12-05.pt"
if [[ ! -f "$DETECTOR" ]]; then
    echo "Detector $DETECTOR missing; attempting download from NVlabs CDN..."
    if curl -L -s -o "$DETECTOR.tmp" "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metrics/inception-2015-12-05.pt"; then
        mv "$DETECTOR.tmp" "$DETECTOR"
        echo "Detector $DETECTOR downloaded successfully."
    else
        echo "Failed to download $DETECTOR. Run 'python prepare_antisymmetry.py' on a node with internet access." >&2
        exit 1
    fi
fi

# Auto-resume logic
RESUME_FLAG=()
if [[ -f "$OUT_DIR/checkpoint.pt" ]]; then
    echo "Found existing checkpoint at $OUT_DIR/checkpoint.pt; resuming training."
    RESUME_FLAG=(--resume)
fi

"${RUNNER[@]}" -m drifting.train_images \
    --out "$OUT_DIR" \
    --data-root data \
    --encoder convnext_tiny.dinov3_lvd1689m \
    --gen-per-class 32 \
    --pos-per-class 32 \
    --steps 20000 \
    --bf16 \
    --eval-samples 50000 \
    --eval-every 2000 \
    --fid-detector "$DETECTOR" \
    --keep-eval-weights \
    --attraction-scale "$A" \
    --repulsion-scale "$R" \
    "${RESUME_FLAG[@]}" \
    "${EXTRA_ARGS[@]}"

echo "Run $NAME completed at $(date)."
