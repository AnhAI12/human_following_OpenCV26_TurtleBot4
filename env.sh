# Use in every new terminal on the ZED Box:  source ~/my_human_following/env.sh
source /opt/ros/humble/setup.bash
# Their workspace is only used to find the ZED camera driver. Do not build in it.
source ~/human_following_ws/install/setup.bash
source "${CONDA_DIR:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate leduyanh_hf
# Keep the YOLO settings file separate too.
export YOLO_CONFIG_DIR=~/my_human_following/.ultralytics
mkdir -p "$YOLO_CONFIG_DIR"
cd ~/my_human_following
