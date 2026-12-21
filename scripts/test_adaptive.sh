#!/bin/bash
#SBATCH --job-name=xcy_adapt_test
#SBATCH --account=def-arashmoh_gpu
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_adapt_test_%j.out
#SBATCH --error=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_adapt_test_%j.err

# DEBUG job for the adaptive (image-aware) refiner. Scores are meaningless.
#   data: PH2 split 0, 8 test images.  Every concept is sent to the VLM (margin_threshold 1.01).
#   refiners: vlmgemma (+ vlmqwen if its checkpoint exists)   classifier: MMed, 0-shot
#
#   sbatch test_adaptive.sh

set -euo pipefail

ADAPT=(vlmgemma vlmqwen)
CLASSIFIERS=(MMed)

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
RUN_DIR="/home/gkianfar/scratch/Amin/Skin/outputs_small/adapt_${SLURM_JOB_ID}"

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

need "$DATA_PATH/PH2/images"
for p in train test; do
    need "$DATA_PATH/PH2/splits/PH2_${p}_split_0.csv"
    need "$DATA_PATH/visual_features/visual_features/PH2_split_0_ExpLICD_image_features_${p}.pkl"
done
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
cd "$RUN_DIR"
echo "Job ${SLURM_JOB_ID} | adaptive DEBUG on PH2 split 0 | refiners: ${ADAPT[*]} | output: $RUN_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

# ---------- Build a tiny copy of PH2 split 0 ----------
mkdir -p mini/PH2/splits
ln -s "$DATA_PATH/PH2/images" mini/PH2/images
python - "$DATA_PATH" <<'PY'
import os, pickle, sys
import numpy as np
import pandas as pd
data = sys.argv[1]
feat = f"{data}/visual_features/visual_features/PH2_split_0_ExpLICD_image_features_"
split = {p: pd.read_csv(f"{data}/PH2/splits/PH2_{p}_split_0.csv") for p in ("train", "test")}
f_train = pickle.load(open(feat + "train.pkl", "rb"))
f_test = pickle.load(open(feat + "test.pkl", "rb"))

test = split["test"].groupby("labels").head(4)          # 4 nevus + 4 melanoma
ids, matrix = list(f_train), np.stack(list(f_train.values()))
keep = set()
for i in test.images:            # the demos that few-shot retrieval will ask for
    order = np.argsort(-(matrix @ np.array(f_test[i])))
    keep.update(ids[j] for j in order[:5])
keep.update(split["train"].groupby("labels").head(4).images)
train = split["train"][split["train"].images.isin(keep)]

for p, df in (("train", train), ("test", test)):
    df.to_csv(f"mini/PH2/splits/PH2_{p}_split_0.csv", index=False)
    lost = [i for i in df.images if not os.path.exists(f"{data}/PH2/images/_{i}.bmp")]
    if lost:
        sys.exit(f"MISSING images (need the name _IMDxxx.bmp): {lost[:5]}")
    print(f"mini {p}: {len(df)} images")
PY

run_stage() {   # run_stage <log name> <args...>
    local log="logs/$1.log"; shift
    echo ">>> $(date '+%H:%M:%S') $log"
    if ! python "$PROJECT_PATH/run_x_to_c_to_y.py" "$@" > "$log" 2>&1; then
        echo "TEST FAILED, last lines of $RUN_DIR/$log:" >&2
        tail -n 40 "$log" >&2
        exit 1
    fi
}

for refiner in "${ADAPT[@]}"; do
    run_stage "concepts_${refiner}" \
        --dataset PH2 --split 0 --model Explicd --concept_extractor Explicd \
        --generate_concepts --margin_threshold 1.01 \
        --data_path "$RUN_DIR/mini" --refiner "$refiner" \
        --vlm_ckpt "${VLM_CKPT[$refiner]}"
done
for clf in "${CLASSIFIERS[@]}"; do
    run_stage "classify_${clf}_0shot" \
        --dataset PH2 --concept_extractor Explicd \
        --llm "$clf" --ckpt "${CKPT[$clf]}" --n_demos 0 \
        --refiner_list "${ADAPT[@]}" --split_list 0
done

FAIL=0
python - <<'PY' || FAIL=1
import glob, sys
import pandas as pd
bad = []
for r in ["vlmgemma", "vlmqwen"]:
    fs = glob.glob(f"results/concept_prediction/*_vlm_decisions_Explicd_refiner_{r}.csv")
    if not fs:
        print(f"{r}: no decisions file (skipped or not run)"); continue
    d = pd.read_csv(fs[0])
    print(f"\n{r}: {len(d)} concept checks on {d.image_id.nunique()} images, {int(d.changed.sum())} changed, "
          f"letter mass {d.letter_mass.mean():.2f}")
    print(d.head(10).to_string(index=False))
    if d.letter_mass.mean() < 0.5:
        bad.append(f"{r}: the VLM puts little probability on the answer letters ({d.letter_mass.mean():.2f}); "
                   "check the chat template / letter tokens")
    if d.empty:
        bad.append(f"{r}: nothing was checked")
if bad:
    sys.exit("TEST FAILED:\n  " + "\n  ".join(bad))
PY
if grep -HnE "Traceback|Refinement error" logs/concepts_*.log -m 3; then FAIL=1; fi
python "$PROJECT_PATH/make_tables.py" --results results || true
if [[ "$FAIL" -ne 0 ]]; then echo "TEST FAILED (see above)" >&2; exit 1; fi
echo "TEST PASSED"
