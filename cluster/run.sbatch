#!/bin/bash -l
#SBATCH --job-name=1011-nlp
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00

set -e
: "${SLURM_JOB_ID:?Run this script through Slurm}"
: "${HW_ROOT:?Export HW_ROOT before submitting the job}"

if [[ -f "$HW_ROOT/activate.sh" ]]; then
    source "$HW_ROOT/activate.sh"
else
    module is-loaded modules/2.5-20261005 || module swap modules modules/2.5-20261005
    module load python/3.12.13
    unset PYTHONPATH PYTHONHOME TRANSFORMERS_CACHE
    export PYTHONNOUSERSITE=1
    export XDG_CACHE_HOME="$HW_ROOT/cache/xdg"
    export HF_HOME="$HW_ROOT/cache/huggingface"
    export HF_HUB_CACHE="$HF_HOME/hub"
    export HF_DATASETS_CACHE="$HF_HOME/datasets"
    export PIP_CACHE_DIR="$HW_ROOT/cache/pip"
    export TMPDIR="$HW_ROOT/tmp/$SLURM_JOB_ID"
    mkdir -p "$TMPDIR"
    source "$HW_ROOT/env/bin/activate"
fi

set -uo pipefail
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export RUN_DIR="$HW_ROOT/results/$SLURM_JOB_ID"
mkdir -p "$RUN_DIR"
cd "$HW_ROOT/repo"

if [[ "${1:-}" == prepare ]]; then
    python -m pip install -r requirements.txt
    python -m pip check
    python -m pip freeze > "$RUN_DIR/packages.txt"
    exec srun python -u src/prepare.py --output-dir "$RUN_DIR"
fi
if [[ "${1:-}" == smoke ]]; then
    shift
    python -m unittest discover -s tests -p test_protocol.py -v
    exec srun python -u -m src.traces "$@"
fi
if [[ "${1:-}" == pilot ]]; then
    shift
    python -m unittest discover -s tests -p test_protocol.py -v
    exec srun python -u -m src.pilot "$@"
fi
if [[ "${1:-}" == calibration ]]; then
    shift
    python -m unittest discover -s tests -p test_protocol.py -v
    srun python -u -m src.analysis "$@"
    exec srun python -u -m src.annotation "$@"
fi
if (( $# == 0 )); then
    echo "Usage: sbatch cluster/run.sbatch prepare | {smoke,pilot} --prepared DIR | calibration --pilot-dir DIR | COMMAND [ARG ...]" >&2
    exit 2
fi
exec srun "$@"
