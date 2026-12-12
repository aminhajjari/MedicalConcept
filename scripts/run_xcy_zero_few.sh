#!/bin/bash
#SBATCH --job-name=xcy_zero_few
#SBATCH --account=def-arashmoh_gpu
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --output=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_zero_few_%j.out
#SBATCH --error=/home/gkianfar/scratch/Amin/Skin/outputs/logs/xcy_zero_few_%j.err

# Nibi cluster. x -> c -> y on PH2 (5 splits), Derm7pt and HAM10000
#   refiners:    rule, mmed, mistral
#   classifiers: MMed, Mistral, Qwen
# One job, two phases:
#   PHASE 1: zero-shot (test images), results saved as soon as it ends
#   PHASE 2: 1, 2, 4, 8-shot (also generates concepts for train images)
# HAM10000 is limited to 2 shots, as in run_full_xcy.sh
#
#   sbatch run_xcy_zero_few.sh
#   RUN_NAME=<old job id> sbatch run_xcy_zero_few.sh   # resume a stopped job

set -euo pipefail

DATASETS=(${DATASETS:-PH2 Derm7pt HAM10000})
SPLITS=(0 1 2 3 4)          # PH2 only
FEW_SHOTS=(1 2 4 8)
REFINERS=(rule mmed mistral)
CLASSIFIERS=(MMed Mistral Qwen)

# ---------- Paths ----------
# The Python code hardcodes PROJECT_PATH too, so do not move the repo.
PROJECT_PATH="/home/gkianfar/scratch/Amin/Skin/MedicalConcept"
CHECKPOINT_PATH="$PROJECT_PATH/checkpoint"
DATA_PATH="$PROJECT_PATH/data"
VENV_PATH="/home/gkianfar/scratch/Amin/conceptvenv311"
# Separate folder per run: never touches the results of run_full_xcy.sh
RUN_DIR="/home/gkianfar/scratch/Amin/Skin/outputs_3x3/${RUN_NAME:-$SLURM_JOB_ID}"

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

# Check BOTH phases now, so the job cannot fail on a missing file hours later
FEWSHOT=1
python - "$DATA_PATH" "$FEWSHOT" "${DATASETS[@]}" <<'PY' || MISSING=1
import os, sys
import pandas as pd
data, fewshot, datasets = sys.argv[1], int(sys.argv[2]) > 0, sys.argv[3:]
bad = []
for ds in datasets:
    parts = ["test", "train"] if fewshot else ["test"]
    files, tags = [], []
    if ds == "PH2":
        for s in range(5):
            tags.append(f"PH2_split_{s}")
            for p in parts:
                ids = pd.read_csv(f"{data}/PH2/splits/PH2_{p}_split_{s}.csv").images
                files += [f"{data}/PH2/images/_{i}.bmp" for i in ids]   # leading underscore
    elif ds == "Derm7pt":
        tags.append(ds)
        for p in parts:
            ids = pd.read_csv(f"{data}/Derm7pt/splits/derm7pt_{p}.csv").images
            files += [f"{data}/Derm7pt/images/{i}.jpg" for i in ids]
    elif ds == "HAM10000":
        tags.append(ds)
        m = pd.read_csv(f"{data}/HAM10000/splits/metadata_ham10000_gt.csv")
        test = m[m.split == "test"]
        rows = [test]
        if fewshot:
            rows.append(m[(m.split == "train") & ~m.lesion_id.isin(test.lesion_id)])
        files += [f"{data}/HAM10000/images/{i}.jpg" for r in rows for i in r.image_id]
    else:
        sys.exit(f"Unknown dataset: {ds}")
    if fewshot:
        files += [f"{data}/visual_features/visual_features/{t}_ExpLICD_image_features_{p}.pkl"
                  for t in tags for p in ("train", "test")]
    files = sorted(set(files))
    lost = [f for f in files if not os.path.exists(f)]
    print(f"{ds}: {len(files) - len(lost)}/{len(files)} files found")
    bad += lost[:5]
if bad:
    print("MISSING (first 5 per dataset):\n  " + "\n  ".join(bad), file=sys.stderr)
    sys.exit(1)
PY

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

echo "Job ${SLURM_JOB_ID} | datasets: ${DATASETS[*]} | shots: 0 then ${FEW_SHOTS[*]}"
echo "Output: $RUN_DIR"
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

# ---------- Pipeline pieces ----------
generate_concepts() {   # generate_concepts <test|all>
    local tag=$1 refiner ds s
    local train_flag=()
    if [[ "$tag" == all ]]; then train_flag=(--predict_for_train_set); fi
    for refiner in "${REFINERS[@]}"; do
        for ds in "${DATASETS[@]}"; do
            local splits=(none)
            if [[ "$ds" == PH2 ]]; then splits=("${SPLITS[@]}"); fi
            for s in "${splits[@]}"; do
                local split_flag=()
                if [[ "$s" != none ]]; then split_flag=(--split "$s"); fi
                run_stage "concepts_${refiner}_${ds}_${s}_${tag}" \
                    --dataset "$ds" "${split_flag[@]}" \
                    --model Explicd --concept_extractor Explicd \
                    --generate_concepts "${train_flag[@]}" \
                    --data_path "$DATA_PATH" --refiner "$refiner"
            done
        done
    done
}

classify() {            # classify <n shots>
    local n=$1 clf ds
    local demos_flag=()
    if [[ "$n" -gt 0 ]]; then demos_flag=(--use_demos); fi
    for clf in "${CLASSIFIERS[@]}"; do
        for ds in "${DATASETS[@]}"; do
            if [[ "$ds" == HAM10000 && "$n" -gt 2 ]]; then continue; fi
            local split_flag=()
            if [[ "$ds" == PH2 ]]; then split_flag=(--split_list "${SPLITS[@]}"); fi
            run_stage "classify_${clf}_${ds}_${n}shot" \
                --dataset "$ds" --concept_extractor Explicd \
                --llm "$clf" --ckpt "${CKPT[$clf]}" \
                "${demos_flag[@]}" --n_demos "$n" \
                --refiner_list "${REFINERS[@]}" "${split_flag[@]}"
        done
    done
}

summarize() {           # writes results/summary.csv from everything finished so far
python - <<'PY'
import glob, os, re
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, recall_score

pat = re.compile(r"(PH2|Derm7pt|HAM10000)(?:_split_(\d))?_(MMed|Mistral|Qwen)_.*"
                 r"_n_demos_(\d+)_refiner_(rule|mmed|mistral)_retrieval_rices\.csv$")
rows = []
for path in glob.glob("results/label_prediction/*.csv"):
    m = pat.match(os.path.basename(path))
    if not m:
        continue
    ds, split, clf, shots, ref = m.groups()
    d = pd.read_csv(path)
    y, p = d.gt_response, d.llm_response
    rows.append(dict(dataset=ds, shots=int(shots), refiner=ref, classifier=clf, N=len(d),
                     BAcc=100 * balanced_accuracy_score(y, p),
                     Sens=100 * recall_score(y, p, pos_label="melanoma", zero_division=0),
                     Spec=100 * recall_score(y, p, pos_label="nevus", zero_division=0)))

keys = ["dataset", "shots", "refiner", "classifier"]
# PH2: mean of the 5 splits, N = total images
t = pd.DataFrame(rows).groupby(keys).agg(
    N=("N", "sum"), BAcc=("BAcc", "mean"), Sens=("Sens", "mean"), Spec=("Spec", "mean")
).round(2).reset_index()
t.to_csv("results/summary.csv", index=False)
print(t.to_string(index=False))
print("\nBalanced accuracy (rows: refiner, columns: classifier)")
for (ds, n), g in t.groupby(["dataset", "shots"]):
    print(f"\n{ds}, {n}-shot")
    print(g.pivot(index="refiner", columns="classifier", values="BAcc").to_string())
PY
}

# ============ PHASE 1: ZERO-SHOT ============
echo "===== PHASE 1: zero-shot ====="
generate_concepts test
classify 0
summarize
# Keep a copy: phase 2 rewrites the concept files
if [[ ! -d results/zeroshot ]]; then
    mkdir -p results/zeroshot
    python "$PROJECT_PATH/analyze_refinement.py"
    cp -r results/concept_prediction results/summary.csv results/refinement_analysis.csv results/zeroshot/
fi
echo "===== PHASE 1 done $(date): $RUN_DIR/results/zeroshot ====="

# ============ PHASE 2: FEW-SHOT ============
echo "===== PHASE 2: few-shot ====="
generate_concepts all
for n in "${FEW_SHOTS[@]}"; do
    classify "$n"
    summarize > /dev/null        # keep summary.csv current after each shot
done

echo "===== FINAL RESULTS (zero + few shot) ====="
summarize
python "$PROJECT_PATH/analyze_refinement.py"

# ---------- Sanity checks: the code hides these failures ----------
echo "===== Who really did the refining? ====="
count() { cat logs/concepts_"$1"_*_all.log | grep -c "$2" || true; }
echo "mmed:    LLM output accepted:       $(count mmed 'LLM refinement successful')"
echo "mmed:    replaced by rule-based:    $(count mmed 'using rule-based fix')"
echo "mmed:    unusable, rebuilt/original: $(count mmed 'LLM produced invalid output')"
echo "mmed:    errors (kept original):    $(count mmed 'LLM refinement error')"
echo "mistral: LLM output accepted:       $(count mistral 'Mistral refinement successful')"
echo "mistral: unusable, rebuilt:        $(count mistral 'Extraction successful')"
echo "mistral: unusable, kept original:  $(count mistral 'Mistral produced invalid output')"
echo "mistral: errors (kept original):    $(count mistral 'Mistral error')"
echo "===== Unparsed classifier answers (counted as nevus) ====="
grep -h "\[PARSE\]" logs/classify_*.log

echo "Finished $(date). Results in $RUN_DIR/results"
