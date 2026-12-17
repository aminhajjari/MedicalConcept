#!/bin/bash
#SBATCH --job-name=xcy_test
#SBATCH --account=def-arashmoh_gpu
#SBATCH --time=0-02:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_test_%j.out
#SBATCH --error=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_test_%j.err

# DEBUG job for run_xcy_zero_few.sh: finds code errors, scores are meaningless.
#   data:        PH2 split 0, 4 test images + their nearest train images
#   refiners:    rule, mmed, mistral
#   classifiers: MMed, Mistral, Qwen
#   shots:       0, 1, 8
# Exits with an error if anything fails, including errors the code hides.
#
#   sbatch test.sh

set -euo pipefail

SHOTS=(0 1 8)
REFINERS=(rule mmed mistral)
CLASSIFIERS=(MMed Mistral Qwen)

# ---------- Paths ----------
# The Python code hardcodes PROJECT_PATH too, so do not move the repo.
PROJECT_PATH="/home/gkianfar/scratch/Amin/Skin/MedicalConcept"
CHECKPOINT_PATH="$PROJECT_PATH/checkpoint"
DATA_PATH="$PROJECT_PATH/data"
VENV_PATH="/home/gkianfar/scratch/Amin/conceptvenv311"
# Separate folder per run: never touches the results of run_full_xcy.sh
RUN_DIR="/home/gkianfar/scratch/Amin/Skin/outputs_test/${SLURM_JOB_ID}"

declare -A CKPT=(
    [MMed]="$CHECKPOINT_PATH/MMed-Llama-3-8B-EnIns"
    [Mistral]="$CHECKPOINT_PATH/Mistral-7B-Instruct"
    [Qwen]="${QWEN_CKPT:-$CHECKPOINT_PATH/Qwen2.5-72B-Instruct}"
)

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

# ---------- Preflight: report everything missing at once ----------
MISSING=0
need() {
    if [[ ! -e "$1" ]]; then echo "MISSING: $1" >&2; MISSING=1; fi
}

need "$PROJECT_PATH/run_x_to_c_to_y.py"
need "$PROJECT_PATH/src/Explicd/model/__init__.py"
need "$CHECKPOINT_PATH/explicd_best.pth"
need "$CHECKPOINT_PATH/ViT/vit_base_patch16_224_orig_in21k.pth"
need "$CHECKPOINT_PATH/BiomedCLIP/open_clip_config.json"
need "$CHECKPOINT_PATH/BiomedCLIP/open_clip_pytorch_model.bin"
need "$CHECKPOINT_PATH/hf_cache/models--microsoft--BiomedCLIP-PubMedBERT_256-vit_base_patch16_224/snapshots/main"
for clf in "${CLASSIFIERS[@]}"; do need "${CKPT[$clf]}/config.json"; done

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
cd "$RUN_DIR"     # the code writes to ./results

echo "Job ${SLURM_JOB_ID} | DEBUG on PH2 split 0 | output: $RUN_DIR"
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

test = split["test"].groupby("labels").head(2)          # 2 nevus + 2 melanoma
ids, matrix = list(f_train), np.stack(list(f_train.values()))
keep = set()
for i in test.images:            # the demos that few-shot retrieval will ask for
    order = np.argsort(-(matrix @ np.array(f_test[i])))
    keep.update(ids[j] for j in order[:5])
keep.update(split["train"].groupby("labels").head(2).images)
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

# ---------- STEP 1: x -> c ----------
# margin_threshold 1.01 marks every concept "uncertain", so both LLM refiners
# are really called on every image (the full job keeps the default 0.2)
for refiner in "${REFINERS[@]}"; do
    run_stage "concepts_${refiner}" \
        --dataset PH2 --split 0 --model Explicd --concept_extractor Explicd \
        --generate_concepts --predict_for_train_set --margin_threshold 1.01 \
        --data_path "$RUN_DIR/mini" --refiner "$refiner"
done

# ---------- STEP 2: c -> y ----------
for n in "${SHOTS[@]}"; do
    DEMOS_FLAG=()
    if [[ "$n" -gt 0 ]]; then DEMOS_FLAG=(--use_demos); fi
    for clf in "${CLASSIFIERS[@]}"; do
        run_stage "classify_${clf}_${n}shot" \
            --dataset PH2 --concept_extractor Explicd \
            --llm "$clf" --ckpt "${CKPT[$clf]}" \
            "${DEMOS_FLAG[@]}" --n_demos "$n" \
            --refiner_list "${REFINERS[@]}" --split_list 0
    done
done

python "$PROJECT_PATH/analyze_refinement.py"

# ---------- STEP 3: errors that the code catches and hides ----------
FAIL=0
if grep -HnE "LLM refinement error|Mistral error|Refinement error" logs/concepts_*.log -m 3; then
    echo "TEST FAILED: a refiner crashed and silently kept the original text" >&2
    FAIL=1
fi
python - <<'PY' || FAIL=1
import glob, sys
import pandas as pd
files = glob.glob("results/label_prediction/*.csv")
bad = []
if len(files) != 27:
    bad.append(f"expected 27 prediction files, found {len(files)}")
few = [pd.read_csv(f).demonstrations for f in files if "_n_demos_0_" not in f]
empty, total = sum(d.isna().sum() for d in few), sum(len(d) for d in few)
print(f"few-shot predictions that got no examples: {empty}/{total}")
if total and empty == total:       # a few can be empty, all of them means broken
    bad.append("few-shot never received any example")
if bad:
    sys.exit("TEST FAILED:\n  " + "\n  ".join(bad[:10]))
PY

# ---------- Information only ----------
echo "===== Who really did the refining? ====="
count() { cat logs/concepts_"$1".log | grep -c "$2" || true; }
echo "mmed:    LLM output accepted:       $(count mmed 'LLM refinement successful')"
echo "mmed:    replaced by rule-based:    $(count mmed 'using rule-based fix')"
echo "mmed:    unusable, rebuilt/original: $(count mmed 'LLM produced invalid output')"
echo "mmed:    errors (kept original):    $(count mmed 'LLM refinement error')"
echo "mistral: LLM output accepted:       $(count mistral 'Mistral refinement successful')"
echo "mistral: unusable, rebuilt:        $(count mistral 'Extraction successful')"
echo "mistral: unusable, kept original:  $(count mistral 'Mistral produced invalid output')"
echo "mistral: errors (kept original):    $(count mistral 'Mistral error')"
echo "===== Unparsed classifier answers (counted as nevus) ====="
echo "total unparsed answers: $(grep -h "\[PARSE\]" logs/classify_*.log | awk '{s+=$(NF-2)} END{print s+0}')"

if [[ "$FAIL" -ne 0 ]]; then
    echo "===== TEST FAILED: do not start the full run. Logs: $RUN_DIR/logs =====" >&2
    exit 1
fi
echo "===== TEST PASSED $(date): safe to start run_xcy_zero_few.sh ====="
