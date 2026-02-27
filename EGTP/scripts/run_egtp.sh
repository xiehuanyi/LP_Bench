#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EGTP_DIR="$(dirname "$SCRIPT_DIR")"

OUTPUT_DIR="${1:-${EGTP_DIR}/outputs/full_eval}"
FINAL_DATA_ROOT="${FINAL_DATA_ROOT:-${EGTP_DIR}/data/ForeLen}"

# Check if final_data_root exists, if not, download the dataset
if [ ! -d "${FINAL_DATA_ROOT}" ]; then
    echo "📂 Data directory not found: ${FINAL_DATA_ROOT}"
    echo "🚀 Starting automatic download of abinzzz/ForeLen..."
    python "${SCRIPT_DIR}/download_forelen.py" --local_dir "${FINAL_DATA_ROOT}"
fi

python "${EGTP_DIR}/main.py" \
    --eval_all \
    --final_data_root "${FINAL_DATA_ROOT}" \
    --output_dir      "${OUTPUT_DIR}" \
    --seed            "${SEED:-42}" \
    --prompt_prefix_k "${PROMPT_PREFIX_K:-4}" \
    --num_bins        "${NUM_BINS:-20}" \
    --lambda_val      "${LAMBDA_VAL:-0.95}" \
    --epochs          "${EPOCHS:-10}" \
    --batch_size      "${BATCH_SIZE:-16}" \
    --lr              "${LR:-2e-5}" \
    --extractor_batch_size "${EXTRACTOR_BS:-64}" \
    --torch_dtype     "${TORCH_DTYPE:-bfloat16}" \
    --skip_existing

echo ""
echo "✅  EGTP full-benchmark evaluation complete."
echo "    Results → ${OUTPUT_DIR}/results.jsonl"
echo "    Summary → ${OUTPUT_DIR}/summary.md"

# ── Print summary table ──────────────────────────────────────────────────────
python3 - "${OUTPUT_DIR}" <<'PYEOF'
import json, os, sys, glob

output_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("OUTPUT_DIR", "outputs/full_eval")

pattern = os.path.join(output_dir, "*", "*", "results.jsonl")
files   = sorted(glob.glob(pattern))

if not files:
    print("  (no results.jsonl found)")
    sys.exit(0)

rows = []
for fpath in files:
    parts = fpath.replace("\\", "/").split("/")
    model, scenario = parts[-3], parts[-2]
    try:
        with open(fpath) as f:
            last = None
            for line in f:
                line = line.strip()
                if line:
                    last = json.loads(line)
        if last is None:
            continue
        r = last.get("results", {})
        rows.append({
            "model":    model,
            "scenario": scenario,
            "mae":      r.get("mae",       float("nan")),
            "best_ep":  r.get("best_epoch", "-"),
        })
    except Exception as e:
        print(f"  [warn] {fpath}: {e}")

if not rows:
    print("  (no valid results found)")
    sys.exit(0)

# Column widths
W = {"model": max(5, max(len(r["model"]) for r in rows)),
     "scenario": max(8, max(len(r["scenario"]) for r in rows))}

HDR  = f"  {'Model':<{W['model']}}  {'Scenario':<{W['scenario']}}  {'MAE':>10}"
SEP  = "  " + "-"*(len(HDR)-2)

print()
print(SEP)
print(HDR)
print(SEP)
for r in rows:
    print(f"  {r['model']:<{W['model']}}  {r['scenario']:<{W['scenario']}}"
          f"  {r['mae']:>10.4f}")
print(SEP)
print()
PYEOF
