#!/usr/bin/env bash
#SBATCH --job-name=harvard_habs_strip
#SBATCH --partition=c
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --array=0-31
# sbatch make_brain_masks.sbatch $DURA_DATA_ROOT/harvard_habs/synthstrip_manifest.tsv
set -euo pipefail

LIST=$1
ok=0
fail=0
while IFS=$'\t' read -r image mask; do
  if [ ! -f "$mask" ]; then
    mkdir -p "$(dirname "$mask")"
    tmp="${mask}.tmp.${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.nii.gz"
    if ~/.cache/synthstrip-1.8/bin/mri_synthstrip -i "$image" -m "$tmp" -t 2 < /dev/null >/dev/null 2>&1; then
      mv -f "$tmp" "$mask"
      ok=$((ok + 1))
    else
      rm -f "$tmp"
      echo "[WARN] SynthStrip failed on $image" >&2
      fail=$((fail + 1))
    fi
  else
    ok=$((ok + 1))
  fi
done < <(tail -n +2 "$LIST" | awk -v s="$SLURM_ARRAY_TASK_ID" '(NR - 1) % 32 == s')
echo "Task ${SLURM_ARRAY_TASK_ID} done: ok=${ok}, fail=${fail}"
if [ "$fail" -gt 0 ]; then
  exit 1
fi
