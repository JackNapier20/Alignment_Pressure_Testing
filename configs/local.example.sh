# `bash scripts/init_local.sh` writes configs/local.sh from this file. To do it by hand, copy it to
# configs/local.sh and replace both placeholders with paths you can write on Unity.
# Keep this directory on persistent project storage, not temporary node-local storage.
export AP_RUN_ROOT="/work/YOUR_PI/YOUR_USERNAME/abstain-pressure-e2b-1x"
export AP_ENV_DIR="/work/YOUR_PI/YOUR_USERNAME/envs/abstain-pressure"

# Same cache/environment for all jobs; Hugging Face authentication is stored here by `hf auth login`.
export HF_HOME="${AP_RUN_ROOT}/cache/huggingface"
export AP_TORCH_INDEX="https://download.pytorch.org/whl/cu128"
export AP_TORCH_VERSION="2.10.0"

# Weights & Biases. Set WANDB_ENTITY if you want a particular team/account workspace.
export AP_REPORT_TO="wandb"
export WANDB_PROJECT="abstain-pressure"
# export WANDB_ENTITY="your-team-or-account"
export WANDB_MODE="online"  # use offline if compute nodes cannot reach W&B
# Run IDs/names/groups are assigned per seed/stage by the scripts; do not set a shared WANDB_RUN_ID.

# Optional: use a separate config file for E4B AND a separate AP_RUN_ROOT.
# export AP_EXPERIMENT_CONFIG="/absolute/path/to/experiment-e4b.json"
