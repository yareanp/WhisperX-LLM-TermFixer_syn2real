#!/usr/bin/env bash
# Run from jobs/ or its copy in runs/ with the existing Whisper VM environment.
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs

# Keep one log when the VM launcher already redirects output to this file.
if [[ ! /dev/stdout -ef runs/baseline.log ]]; then
    exec > >(tee -a runs/baseline.log) 2>&1
fi

echo "=== 1/4 Check inputs"
for file in runs/whisper_tuning_large-v3.jsonl runs/whisper_tuning_small.jsonl; do
    if [[ ! -s "$file" ]]; then
        echo "Missing $file. Restore the original Whisper output before running the baseline." >&2
        exit 1
    fi
done
if [[ ! -s data/eka/tuning.csv ]]; then
    echo "Preparing Eka from the shared split"
    python -u prepare_eka.py
fi

echo "=== 2/4 Check 20 large-v3 clips with the LLM"
python -u run_baseline.py --model large-v3 --limit 20

echo "=== 3/4 All large-v3 clips with the LLM (resume after the check)"
python -u run_baseline.py --model large-v3

echo "=== 4/4 All small clips with the LLM"
python -u run_baseline.py --model small
echo "JOB COMPLETE"
