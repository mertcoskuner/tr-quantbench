#!/bin/bash
# Submit all sbatch scripts in this directory.
set -e
for f in "$(dirname "$0")"/*.sh; do
    [ "$(basename "$f")" = "submit_all.sh" ] && continue
    echo "sbatch $f"
    sbatch "$f"
done
