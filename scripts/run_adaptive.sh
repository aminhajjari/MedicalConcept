#!/bin/bash
#SBATCH --job-name=xcy_adaptive
#SBATCH --account=def-arashmoh_gpu
#SBATCH --time=1-00:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_adaptive_%j.out
#SBATCH --error=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_adaptive_%j.err

# Adaptive (image-aware) refiner, zero-shot, full datasets.
#   Explicd -> VLM re-checks the low-confidence concepts (MedGemma and/or Qwen-VL) -> LLM classifier
#   refiners:    vlmgemma, vlmqwen        classifiers: MMed, Mistral, Qwen
# The text-only baselines (rule, mmed, mistral) are COPIED from an earlier finished job, so the
# comparison table (TABLE 4) has all five refiners.
#
#   sbatch run_adaptive.sh
#   BASELINE_RUN=zero_30779613 sbatch run_adaptive.sh
#   VLM_MODE=vlm sbatch run_adaptive.sh        # VLM overrides instead of fusing with Explicd
#   RUN_NAME=<old job id> sbatch run_adaptive.sh   # resume a stopped job

set -euo pipefail

DATASETS=(${DATASETS:-PH2 Derm7pt HAM10000})
SPLITS=(0 1 2 3 4)          # PH2 only
ADAPT=(${ADAPT:-vlmgemma vlmqwen})
BASELINE_REFINERS=(rule mmed mistral)
CLASSIFIERS=(MMed Mistral Qwen)
VLM_MODE="${VLM_MODE:-fuse}"
BASELINE_RUN="${BASELINE_RUN:-zero_30779613}"

PROJECT_PATH="/home/gkianfar/scratch/Amin/Skin/MedicalConcept"
CHECKPOINT_PATH="$PROJECT_PATH/checkpoint"
DATA_PATH="$PROJECT_PATH/data"
VENV_PATH="/home/gkianfar/scratch/Amin/conceptvenv311"
GEMMA_CKPT="${GEMMA_CKPT:-$CHECKPOINT_PATH/MedGemma-4b-it}"
QWENVL_CKPT="${QWENVL_CKPT:-$CHECKPOINT_PATH/Qwen2.5-VL-7B-Instruct}"
declare -A VLM_CKPT=( [vlmgemma]="$GEMMA_CKPT" [vlmqwen]="$QWENVL_CKPT" )
declare -A CKPT=(
    [MMed]="$CHECKPOINT_PATH/MMed-Llama-3-8B-EnIns"
    [Mistral]="$CHECKPOINT_PATH/Mistral-7B-Instruct"
    [Qwen]="${QWEN_CKPT:-$CHECKPOINT_PATH/Qwen2.5-72B-Instruct}"
)
BASELINE_DIR="/home/gkianfar/scratch/Amin/Skin/outputs_3x3/$BASELINE_RUN/results"
RUN_DIR="/home/gkianfar/scratch/Amin/Skin/outputs_3x3/adaptive_${RUN_NAME:-$SLURM_JOB_ID}"

# ---------- Environment ----------
module purge
module load gcc python/3.11.5 opencv/4.13.0 arrow
source "$VENV_PATH/bin/activate"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TIMM_FUSED_ATTN=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$CHECKPOINT_PATH/hf_cache"
export HF_HUB_CACHE="$HF_HOME"
export PYTHONWARNINGS="ignore"
export PYTHONUNBUFFERED=1


# ---------- Preflight ----------
MISSING=0
need() { if [[ ! -e "$1" ]]; then echo "MISSING: $1" >&2; MISSING=1; fi; }
need "$PROJECT_PATH/run_x_to_c_to_y.py"
need "$PROJECT_PATH/vlm_refiner.py"
need "$PROJECT_PATH/src/Explicd/model/__init__.py"
need "$CHECKPOINT_PATH/explicd_best.pth"
need "$CHECKPOINT_PATH/ViT/vit_base_patch16_224_orig_in21k.pth"
need "$CHECKPOINT_PATH/BiomedCLIP/open_clip_config.json"
need "$CHECKPOINT_PATH/BiomedCLIP/open_clip_pytorch_model.bin"
need "$CHECKPOINT_PATH/hf_cache/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots/main"
for clf in "${CLASSIFIERS[@]}"; do need "${CKPT[$clf]}/config.json"; done

# adaptive refiners whose vision checkpoint is missing are skipped (not fatal)
KEEP=()
for r in "${ADAPT[@]}"; do
    if [[ -e "${VLM_CKPT[$r]}/config.json" ]]; then KEEP+=("$r")
    else echo "WARNING: no checkpoint for $r at ${VLM_CKPT[$r]} -> skipped" >&2; fi
done
ADAPT=("${KEEP[@]}")
if [[ ${#ADAPT[@]} -eq 0 ]]; then echo "MISSING: no adaptive-refiner checkpoint found" >&2; MISSING=1; fi

need "$BASELINE_DIR/label_prediction"
# openai / google.genai are imported at the top of the main script even if unused
python - <<'PY' || MISSING=1
import importlib, sys
mods = ["torch", "transformers", "accelerate", "bitsandbytes", "sentencepiece",
        "open_clip", "timm", "cv2", "pandas", "sklearn", "openai",
        "google.genai"]
bad = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append(f"{m} ({type(e).__name__}: {e})")
if bad:
    print("MISSING python modules:\n  " + "\n  ".join(bad), file=sys.stderr)
    sys.exit(1)
PY

if [[ "$MISSING" -ne 0 ]]; then
    echo "Preflight failed. Fix the items above and resubmit." >&2
    exit 1
fi

mkdir -p "$RUN_DIR/logs"
cd "$RUN_DIR"     # the code writes to ./results

echo "Job ${SLURM_JOB_ID} | adaptive refiners: ${ADAPT[*]} | mode: $VLM_MODE | datasets: ${DATASETS[*]}"
echo "Output: $RUN_DIR   baselines from: $BASELINE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

run_stage() {   # run_stage <log name> <args...>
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


# ---------- 1. baselines (copied, zero-shot, with hint) ----------
mkdir -p results/label_prediction
n=0
for f in "$BASELINE_DIR"/label_prediction/*_n_demos_0_refiner_{rule,mmed,mistral}_retrieval_rices.csv; do
    [[ -e "$f" ]] || continue
    cp -n "$f" results/label_prediction/; n=$((n+1))
done
echo "copied $n baseline prediction files"
if [[ "$n" -eq 0 ]]; then echo "ERROR: no baseline files in $BASELINE_DIR" >&2; exit 1; fi

# ---------- 2. x -> c with the adaptive refiners ----------
for refiner in "${ADAPT[@]}"; do
    for ds in "${DATASETS[@]}"; do
        splits=(none); if [[ "$ds" == PH2 ]]; then splits=("${SPLITS[@]}"); fi
        for s in "${splits[@]}"; do
            split_flag=(); if [[ "$s" != none ]]; then split_flag=(--split "$s"); fi
            run_stage "concepts_${refiner}_${ds}_${s}" \
                --dataset "$ds" "${split_flag[@]}" \
                --model Explicd --concept_extractor Explicd --generate_concepts \
                --data_path "$DATA_PATH" --refiner "$refiner" \
                --vlm_ckpt "${VLM_CKPT[$refiner]}" --vlm_mode "$VLM_MODE"
        done
    done
done

# ---------- 3. c -> y (zero-shot) ----------
for clf in "${CLASSIFIERS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        split_flag=(); if [[ "$ds" == PH2 ]]; then split_flag=(--split_list "${SPLITS[@]}"); fi
        run_stage "classify_${clf}_${ds}_0shot" \
            --dataset "$ds" --concept_extractor Explicd \
            --llm "$clf" --ckpt "${CKPT[$clf]}" --n_demos 0 \
            --refiner_list "${ADAPT[@]}" "${split_flag[@]}"
    done
done

# ---------- 4. results ----------
echo "===== RESULTS (see TABLE 4 for the adaptive-vs-text-only comparison) ====="
python "$PROJECT_PATH/make_tables.py" --results results
python "$PROJECT_PATH/analyze_refinement.py" || true

echo "===== How much did the adaptive refiners change? ====="
python - <<'PY'
import glob, pandas as pd
for r in ["vlmgemma", "vlmqwen"]:
    fs = glob.glob(f"results/concept_prediction/*_vlm_decisions_Explicd_refiner_{r}.csv")
    if not fs: continue
    d = pd.concat([pd.read_csv(f) for f in fs])
    imgs = d.image_id.nunique()
    print(f"{r}: {len(d)} uncertain concepts checked on {imgs} images, "
          f"{int(d.changed.sum())} concepts changed on {d[d.changed].image_id.nunique()} images; "
          f"mean letter-probability mass {d.letter_mass.mean():.2f}")
    print(d.groupby("concept").changed.agg(["size", "sum"]).rename(columns={"size": "checked", "sum": "changed"}).to_string())

print("\n--- predictions that differ from the rule-refiner baseline ---")
def get(clf, ds, ref):
    fs = [f for f in glob.glob(f"results/label_prediction/{ds}*_{clf}_*n_demos_0_refiner_{ref}_retrieval_rices.csv")]
    return pd.concat([pd.read_csv(f).assign(src=f) for f in sorted(fs)]) if fs else None
for ds in ["PH2", "Derm7pt", "HAM10000"]:
    for clf in ["MMed", "Mistral", "Qwen"]:
        base = get(clf, ds, "rule")
        if base is None: continue
        for r in ["vlmgemma", "vlmqwen"]:
            o = get(clf, ds, r)
            if o is None: continue
            key = ["src_key", "image_id"]
            b = base.assign(src_key=base.src.str.replace("_refiner_rule", "")); o = o.assign(src_key=o.src.str.replace(f"_refiner_{r}", ""))
            m = b.merge(o, on=key, suffixes=("_rule", "_vlm"))
            print(f"{ds:9s} {clf:8s} {r:9s}: {(m.llm_response_rule != m.llm_response_vlm).sum():4d} of {len(m)} answers differ")
PY
echo "Finished $(date). Results in $RUN_DIR/results (tables/tables.txt)"
