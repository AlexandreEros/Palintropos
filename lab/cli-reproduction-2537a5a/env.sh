# Source this before using tropoi in this lab directory.
# tropoi = editable install of the clean checkout /home/user/Projects/Palintropos-main-2537a5a (origin/main 2537a5a).
export PATH=/home/user/.venvs/palintropos-main/bin:$PATH
N=/home/user/.venvs/consolidation-gpu/lib/python3.13/site-packages/nvidia
export LD_LIBRARY_PATH=$N/cuda_nvrtc/lib:$N/cublas/lib:$N/cufft/lib:$N/curand/lib:${LD_LIBRARY_PATH:-}
# User-owned experiment documents, found by name:
export TROPOI_EXPERIMENT_PATH=/home/user/palintropos-lab/experiments
