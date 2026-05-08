#!/bin/bash

if [ -z "$1" ]; then
    echo "Usage: $0 <path_to_batch_file>"
    exit 1
fi

BATCH_FILE=$1

SUBMIT_OUTPUT=$(sbatch "$BATCH_FILE")
echo "$SUBMIT_OUTPUT"

JOB_ID=$(echo "$SUBMIT_OUTPUT" | awk '{print $4}')

if [ -z "$JOB_ID" ]; then
    echo "Error: Could not extract Job ID."
    exit 1
fi

while true; do
    LINE_COUNT=$(squeue -j "$JOB_ID" 2>/dev/null | wc -l)
    
    if [ "$LINE_COUNT" -le 1 ]; then
        break
    fi
    
    clear
    echo "Every 2.0s: squeue -j $JOB_ID"
    echo ""
    squeue -j "$JOB_ID"
    
    sleep 2
done

OUT_FILE="slurm_logs/slurm-${JOB_ID}.out"
ERR_FILE="slurm_logs/slurm-${JOB_ID}.err"

echo -e "\n=== Job $JOB_ID has finished ==="
echo -e "Output logs located at: $OUT_FILE and $ERR_FILE\n"

sleep 1 

echo -e "\n>>> CONTENTS OF $ERR_FILE <<<"
if [ -f "$ERR_FILE" ]; then
    cat "$ERR_FILE"
else
    echo "(File not found or empty)"
fi

echo ">>> CONTENTS OF $OUT_FILE <<<"
if [ -f "$OUT_FILE" ]; then
    cat "$OUT_FILE"
else
    echo "(File not found or empty)"
fi