#!/usr/bin/env bash
# Run ONCE on the ZED Box: copies the seniors' conda environment into a new one.
# The original environment is only read, never changed.
set -e
SOURCE_ENV=human_following
MY_ENV=leduyanh_hf
CONDA_DIR=${CONDA_DIR:-$HOME/miniforge3}

source "$CONDA_DIR/etc/profile.d/conda.sh"
# No internet is needed: skip conda's online news messages.
export CONDA_NUMBER_CHANNEL_NOTICES=0

check_env() {
  conda activate "$MY_ENV"
  python - "$MY_ENV" <<'PY'
import sys
import cv2, lap, numpy, torch, ultralytics
ok = True
for module in (torch, ultralytics, cv2, numpy, lap):
    mine = f'/envs/{sys.argv[1]}/' in module.__file__
    ok = ok and mine
    print('OK    ' if mine else 'SHARED', module.__name__, module.__file__)
cuda = torch.cuda.is_available()
print('CUDA  ', cuda)
sys.exit(0 if ok and cuda else 1)
PY
}

if [ -d "$CONDA_DIR/envs/$MY_ENV" ]; then
  echo "Environment $MY_ENV already exists, checking it..."
else
  need=$(du -sk "$CONDA_DIR/envs/$SOURCE_ENV" | cut -f1)
  free=$(df -Pk "$CONDA_DIR" | awk 'NR==2 {print $4}')
  echo "Needed: $((need / 1024)) MB, free: $((free / 1024)) MB"
  if [ "$free" -lt $((need + 2 * 1024 * 1024)) ]; then
    echo "Not enough free disk space (2 GB must stay free). Nothing was created."
    exit 1
  fi
  conda create -y --offline --name "$MY_ENV" --clone "$SOURCE_ENV"
fi

if check_env; then
  echo "RESULT: READY"
else
  echo "RESULT: NOT READY, send the lines above"
  exit 1
fi
