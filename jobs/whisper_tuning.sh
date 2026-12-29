#!/usr/bin/env bash
# First VM job: Whisper on the Eka tuning set, all 10 transcripts per clip.
# Copy to runs/ and start with: bash ~/start_job.sh whisper_tuning
set -eo pipefail

echo "=== 1/4 Packages and Eka"
python -m pip install -q "numpy<2" "torch==2.4.1" wordfreq pyarrow==23.0.0
[ -f data/eka/tuning.csv ] || python prepare_eka.py

echo "=== 2/4 Quick check: 30 clips per model"
python transcribe_eka.py --model small --limit 30
python transcribe_eka.py --model large-v3 --limit 30
echo "CHECK PASSED: the full run starts now"

echo "=== 3/4 All tuning clips"
python transcribe_eka.py --model small
python transcribe_eka.py --model large-v3

echo "=== 4/4 Scores"
python score_eka.py
echo "JOB COMPLETE"
