#!/bin/bash
#SBATCH --job-name=xcy_nohint
#SBATCH --account=def-arashmoh_gpu
#SBATCH --time=0-08:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_nohint_%j.out
#SBATCH --error=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_nohint_%j.err

# Zero-shot WITHOUT the hint (--no_hint). Classifier stage only.
# It reuses the concepts of a finished run (no Explicd, no refiners), so it is fast.
# Without the hint the LLMs must decide on their own knowledge, so MMed / Mistral / Qwen
# should finally differ from each other.
#
#   sbatch run_nohint.sh
#   SRC_RUN=30596846 sbatch run_nohint.sh      # which finished run supplies the concepts

set -euo pipefail

SRC_RUN="${SRC_RUN:-30596846}"
DATASETS=(PH2 Derm7pt HAM10000)
SPLITS=(0 1 2 3 4)
REFINERS=(rule mmed mistral)
CLASSIFIERS=(MMed Mistral Qwen)

PROJECT_PATH="/home/gkianfar/scratch/Amin/Skin/MedicalConcept"
CHECKPOINT_PATH="$PROJECT_PATH/checkpoint"
VENV_PATH="/home/gkianfar/scratch/Amin/conceptvenv311"
SRC_DIR="/home/gkianfar/scratch/Amin/Skin/outputs_3x3/$SRC_RUN"
RUN_DIR="/home/gkianfar/scratch/Amin/Skin/outputs_3x3/nohint_${RUN_NAME:-$SLURM_JOB_ID}"

declare -A CKPT=(
    [MMed]="$CHECKPOINT_PATH/MMed-Llama-3-8B-EnIns"
    [Mistral]="$CHECKPOINT_PATH/Mistral-7B-Instruct"
    [Qwen]="${QWEN_CKPT:-$CHECKPOINT_PATH/Qwen2.5-72B-Instruct}"
)

module purge
module load gcc python/3.11.5 opencv/4.13.0 arrow
source "$VENV_PATH/bin/activate"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TIMM_FUSED_ATTN=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$CHECKPOINT_PATH/hf_cache" HF_HUB_CACHE="$CHECKPOINT_PATH/hf_cache"
export PYTHONWARNINGS="ignore" PYTHONUNBUFFERED=1

# ---------- Preflight ----------
MISSING=0
need() { if [[ ! -e "$1" ]]; then echo "MISSING: $1" >&2; MISSING=1; fi; }
need "$PROJECT_PATH/run_x_to_c_to_y.py"
need "$PROJECT_PATH/make_tables.py"
need "$SRC_DIR/results/concept_prediction"
for clf in "${CLASSIFIERS[@]}"; do need "${CKPT[$clf]}/config.json"; done
for r in "${REFINERS[@]}"; do
    need "$SRC_DIR/results/concept_prediction/Derm7pt_dermatology_reports_generated_by_Explicd_refiner_${r}_raw_values_False.csv"
    need "$SRC_DIR/results/concept_prediction/HAM10000_dermatology_reports_generated_by_Explicd_refiner_${r}_raw_values_False.csv"
    for s in "${SPLITS[@]}"; do
        need "$SRC_DIR/results/concept_prediction/PH2_split_${s}_dermatology_reports_generated_by_Explicd_refiner_${r}_raw_values_False.csv"
    done
done
if [[ "$MISSING" -ne 0 ]]; then echo "Preflight failed." >&2; exit 1; fi

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/results"
cd "$RUN_DIR"
# read the old concepts through a link, never copy or change them
[[ -e results/concept_prediction ]] || ln -s "$SRC_DIR/results/concept_prediction" results/concept_prediction

echo "Job ${SLURM_JOB_ID} | NO-HINT zero-shot | concepts from run $SRC_RUN"
echo "Output: $RUN_DIR"

run_stage() {
    local log="logs/$1.log" done_mark="logs/$1.done"; shift
    if [[ -e "$done_mark" ]]; then echo "--- already done: $log"; return 0; fi
    echo ">>> $(date '+%H:%M:%S') $log"
    if ! python "$PROJECT_PATH/run_x_to_c_to_y.py" "$@" > "$log" 2>&1; then
        echo "ERROR: stage failed, last lines of $RUN_DIR/$log:" >&2
        tail -n 40 "$log" >&2
        exit 1
    fi
    touch "$done_mark"
}

for clf in "${CLASSIFIERS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        split_flag=()
        if [[ "$ds" == PH2 ]]; then split_flag=(--split_list "${SPLITS[@]}"); fi
        run_stage "classify_${clf}_${ds}_0shot_nohint" \
            --dataset "$ds" --concept_extractor Explicd \
            --llm "$clf" --ckpt "${CKPT[$clf]}" \
            --n_demos 0 --no_hint \
            --refiner_list "${REFINERS[@]}" "${split_flag[@]}"
    done
done

echo "===== NO-HINT ZERO-SHOT RESULTS ====="
python "$PROJECT_PATH/make_tables.py" --results results --nohint

echo "===== how often the three classifiers disagree (rule refiner) ====="
python - <<'PY'
import pandas as pd, glob
def get(clf, ds):
    fs = glob.glob(f"results/label_prediction/{ds}*_{clf}_*n_demos_0_refiner_rule_retrieval_rices_nohint.csv")
    return pd.concat([pd.read_csv(f) for f in sorted(fs)]).set_index("image_id") if fs else None
for ds in ["PH2", "Derm7pt", "HAM10000"]:
    d = {c: get(c, ds) for c in ["MMed", "Mistral", "Qwen"]}
    if any(v is None for v in d.values()): continue
    for a, b in [("MMed","Mistral"), ("MMed","Qwen"), ("Mistral","Qwen")]:
        n = (d[a].llm_response != d[b].llm_response.reindex(d[a].index)).sum()
        print(f"{ds}: {a} vs {b}: {n} different answers of {len(d[a])}")
PY
echo "Finished $(date). Results in $RUN_DIR/results"
echo "total unparsed answers: $(grep -h "\[PARSE\]" logs/classify_*.log | awk '{s+=$(NF-2)} END{print s+0}')"
