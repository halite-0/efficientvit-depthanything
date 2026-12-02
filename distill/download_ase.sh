#!/bin/bash
# Download ASE scenes 100-399 (chunks 10-39, 10 scenes per chunk) into scratch, and link the 100 scenes
# already in $OLD_ROOT (home) so that $DEST/<0..399> is one complete root. Home quota is ~full, so scratch it is.
# Idempotent: finished chunks are skipped, so just resubmit if it dies. From the repo root:
#   sbatch distill/download_ase.sh
# Uses the data-transfer partition (compute nodes may not reach the internet).

#SBATCH --job-name=ase-download
#SBATCH -p mit_data_transfer
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 24:00:00
#SBATCH --output=logs/slurm_%x_%j.out
#SBATCH --error=logs/slurm_%x_%j.err

PYTHON=/home/joycequ/efficientvit-depthanything/env/bin/python
DOWNLOADER=/home/joycequ/efficientvit-depthanything/projectaria_tools/projects/AriaSyntheticEnvironment/aria_synthetic_environments_downloader.py
CDN_FILE=/home/joycequ/dataset/aria/aria_synthetic_environments_dataset_download_urls.json   # signed URLs expire; re-download from the ASE site if so
OLD_ROOT=/home/joycequ/dataset/aria            # scenes 0-99 already here
DEST=${DEST:-/home/joycequ/orcd/scratch/ase_0-399}      # new combined root (override with --export=ALL,DEST=...)
FIRST_CHUNK=${FIRST_CHUNK:-10} LAST_CHUNK=${LAST_CHUNK:-39}   # scenes 100-399 (chunk c = scenes 10c .. 10c+9)
LINK_OLD=${LINK_OLD:-1}                        # 0 = do not symlink scenes 0-99 into $DEST

set -u
mkdir -p "$DEST"

# scenes 0-99: symlink to the existing copy (no duplication)
[ "$LINK_OLD" = 1 ] && for i in $(seq 0 99); do
    [ -d "$OLD_ROOT/$i" ] && ln -sfn "$OLD_ROOT/$i" "$DEST/$i" || echo "WARN: $OLD_ROOT/$i missing"
done

for c in $(seq $FIRST_CHUNK $LAST_CHUNK); do
    lo=$((c * 10)); hi=$((lo + 9))
    if [ -f "$DEST/.chunk_$c.done" ]; then echo "[skip] chunk $c (scenes $lo-$hi)"; continue; fi
    echo "[chunk $c] scenes $lo-$hi  $(date)"
    rm -f "$DEST/train_chunk_$(printf %07d $c).zip"          # leftover from an interrupted attempt
    $PYTHON "$DOWNLOADER" --set train --scene-ids "$lo-$hi" --cdn-file "$CDN_FILE" \
        --output-dir "$DEST" --unzip True || { echo "FAILED chunk $c"; exit 1; }
    # mark done only if all 10 scenes have frames
    ok=1; for s in $(seq $lo $hi); do [ -d "$DEST/$s/rgb" ] || ok=0; done
    [ $ok = 1 ] && touch "$DEST/.chunk_$c.done" || { echo "chunk $c incomplete"; exit 1; }
done
echo "[done] $(ls -d "$DEST"/[0-9]* | wc -l) scene dirs in $DEST"
