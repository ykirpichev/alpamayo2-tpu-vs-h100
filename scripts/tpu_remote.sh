#!/bin/bash
# Runs inside a GCP ct6e-standard-1t (or ct6e-standard-4t) VM using vllm/vllm-torchtpu:v0.32.0.
set -uo pipefail

IMAGE=${IMAGE:-vllm/vllm-torchtpu:v0.32.0}
MODEL_REPO="nvidia/Alpamayo2-Edge-Robotics"
MODEL_REV="633166207f038c0f2f986b98bb2237e081f07c0d"
A2E_REV="43ad0a2734b3ffdf848ef3bb41ceb26019d3aaf8"
MODEL_DIR="/dev/shm/Alpamayo2-Edge-Robotics"
RES="$HOME/a2e-results"
CACHE="$HOME/cache"
mkdir -p "$RES" "$CACHE/torch_tpu" "$CACHE/hf"

log() { echo "$(date -u +%FT%TZ) $*"; }

if ! command -v docker >/dev/null 2>&1; then
  log "Installing docker.io..."
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io
  sudo systemctl enable --now docker
fi

log "Pulling $IMAGE..."
sudo docker pull -q "$IMAGE" || { log "ERROR: docker pull failed"; exit 1; }

sudo docker rm -f a2e-tpu >/dev/null 2>&1 || true
log "Starting TorchTPU container..."
sudo docker run -d --name a2e-tpu --privileged --net host --shm-size 36g \
  -v /dev/shm:/dev/shm \
  -v "$HOME/repo:/repo" \
  -v "$RES:/results" \
  -v "$CACHE:/cache" \
  -e TORCH_TPU_COMPILATION_CACHE_DIR=/cache/torch_tpu \
  -e HF_HOME=/cache/hf \
  -e HF_XET_HIGH_PERFORMANCE=1 \
  -e PYTHONPATH=/repo/src \
  -w /repo \
  --entrypoint sleep "$IMAGE" infinity || { log "ERROR: docker run failed"; exit 1; }

X() { sudo docker exec a2e-tpu bash -lc "$*"; }

log "Checking base Torch + TorchTPU inside container..."
X "python3 -c 'import torch, torch_tpu; print(\"torch\", torch.__version__, \"tpu\", getattr(torch_tpu, \"__version__\", \"ok\"), \"dev\", torch.device(\"tpu\"))'"

log "Installing transformers==5.17.0 and alpamayo2-edge-robotics (--no-deps to preserve torch/torch_tpu)..."
X "pip install -q --no-deps 'transformers==5.17.0' 'huggingface-hub>=1.0,<2' 'safetensors>=0.8.0' 'tokenizers>=0.23' 'hf-transfer' 'pillow>=11.0' 'pyarrow>=18.0'"
X "pip install -q --no-deps 'git+https://github.com/NVlabs/alpamayo2-edge-robotics.git@${A2E_REV}'"
X "python3 -c 'import torch, torch_tpu, transformers, alpamayo2_edge_robotics; print(\"READY transformers\", transformers.__version__)'"

log "Downloading $MODEL_REPO@$MODEL_REV to $MODEL_DIR..."
X "python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('$MODEL_REPO', revision='$MODEL_REV', local_dir='$MODEL_DIR', max_workers=16)\" && du -sh $MODEL_DIR"

MB4_OK=0
log "Running TPU v6e-1 benchmark 1: MB=4 + vision&backbone grad_ckpt, pad=1408, GBS=16 (eager)..."
if X "python3 -m a2e_bench.trainer \
  --run-name tpu_v6e1_dense_mb4_gc_gbs16 \
  --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
  --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
  --micro-batch-size 4 --global-batch-size 16 --steps 12 --bench-warmup-steps 2 \
  --pad-to-len 1408 --prebatch --num-workers 0 \
  --out-json /results/tpu_v6e1_dense_mb4_gc_gbs16.json"; then
  MB4_OK=1
else
  log "WARN: mb4_gc failed"
fi

MB4_COMPILE_OK=0
log "Running TPU v6e-1 benchmark 2: MB=4 + vision&backbone grad_ckpt + torch.compile, pad=1408, GBS=16..."
if X "python3 -m a2e_bench.trainer \
  --run-name tpu_v6e1_dense_mb4_gc_compile_gbs16 \
  --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
  --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
  --micro-batch-size 4 --global-batch-size 16 --steps 10 --bench-warmup-steps 2 \
  --pad-to-len 1408 --prebatch --num-workers 0 \
  --out-json /results/tpu_v6e1_dense_mb4_gc_compile_gbs16.json"; then
  MB4_COMPILE_OK=1
else
  log "WARN: mb4_gc_compile failed"
fi

MB2_COMPILE_OK=0
log "Running TPU v6e-1 benchmark 3: MB=2 + vision&backbone grad_ckpt + torch.compile, pad=1408, GBS=16..."
if X "python3 -m a2e_bench.trainer \
  --run-name tpu_v6e1_dense_mb2_gc_compile_gbs16 \
  --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
  --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
  --micro-batch-size 2 --global-batch-size 16 --steps 10 --bench-warmup-steps 2 \
  --pad-to-len 1408 --prebatch --num-workers 0 \
  --out-json /results/tpu_v6e1_dense_mb2_gc_compile_gbs16.json"; then
  MB2_COMPILE_OK=1
else
  log "WARN: mb2_gc_compile failed"
fi

if [ "$MB4_COMPILE_OK" = "1" ]; then
  log "Running TPU v6e-1 benchmark 4: MB=4 + grad_ckpt + torch.compile, pad=1408, GBS=64 (direct amortized-opt)..."
  X "python3 -m a2e_bench.trainer \
    --run-name tpu_v6e1_dense_mb4_gc_compile_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
    --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
    --micro-batch-size 4 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len 1408 --prebatch --num-workers 0 \
    --out-json /results/tpu_v6e1_dense_mb4_gc_compile_gbs64.json" || log "WARN: mb4_gc_compile_gbs64 failed"
fi

if [ "$MB4_OK" = "1" ]; then
  log "Running TPU v6e-1 benchmark 5: MB=4 + grad_ckpt, pad=1408, GBS=64 (direct amortized-opt eager)..."
  X "python3 -m a2e_bench.trainer \
    --run-name tpu_v6e1_dense_mb4_gc_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
    --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
    --micro-batch-size 4 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len 1408 --prebatch --num-workers 0 \
    --out-json /results/tpu_v6e1_dense_mb4_gc_gbs64.json" || log "WARN: mb4_gc_gbs64 failed"
elif [ "$MB2_COMPILE_OK" = "1" ]; then
  log "Running TPU v6e-1 benchmark 5 (fallback): MB=2 + grad_ckpt + torch.compile, pad=1408, GBS=64..."
  X "python3 -m a2e_bench.trainer \
    --run-name tpu_v6e1_dense_mb2_gc_compile_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
    --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
    --micro-batch-size 2 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len 1408 --prebatch --num-workers 0 \
    --out-json /results/tpu_v6e1_dense_mb2_gc_compile_gbs64.json" || log "WARN: mb2_gc_compile_gbs64 failed"
else
  log "Running TPU v6e-1 benchmark 5 (fallback): MB=2 + grad_ckpt, pad=1408, GBS=64..."
  X "python3 -m a2e_bench.trainer \
    --run-name tpu_v6e1_dense_mb2_gc_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
    --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
    --micro-batch-size 2 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len 1408 --prebatch --num-workers 0 \
    --out-json /results/tpu_v6e1_dense_mb2_gc_gbs64.json" || log "WARN: mb2_gc_gbs64 failed"
fi

if [ "$MB4_OK" = "1" ]; then
  log "Running TPU v6e-1 benchmark 6: MB=8 + vision&backbone grad_ckpt, pad=1408, GBS=16 (HBM/MXU scaling)..."
  X "python3 -m a2e_bench.trainer \
    --run-name tpu_v6e1_dense_mb8_gc_gbs16 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
    --model-dir $MODEL_DIR --data-dir /tmp/a2e_synth_data \
    --micro-batch-size 8 --global-batch-size 16 --steps 8 --bench-warmup-steps 2 \
    --pad-to-len 1408 --prebatch --num-workers 0 \
    --out-json /results/tpu_v6e1_dense_mb8_gc_gbs16.json" || log "WARN: mb8_gc failed"
fi

log "ALL_TPU_RUNS_DONE"
ls -la "$RES"
