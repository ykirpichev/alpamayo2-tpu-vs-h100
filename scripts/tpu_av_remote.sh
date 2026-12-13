#!/bin/bash
# Runs inside a GCP ct6e-standard-1t (or ct6e-standard-4t) VM using vllm/vllm-torchtpu:v0.32.0
# for the 6-camera Autonomous Driving (AV) SFT benchmark on nvidia/Alpamayo2-Edge.
set -uo pipefail

IMAGE=${IMAGE:-vllm/vllm-torchtpu:v0.32.0}
MACHINE_TYPE=${MACHINE_TYPE:-ct6e-standard-1t}
MODEL_REPO="nvidia/Alpamayo2-Edge"
MODEL_REV="b92b6aa326bd3e2235db28f248ad5a30b5890e64"
A2E_AV_REV="02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e"
MODEL_DIR="/dev/shm/Alpamayo2-Edge"
DATA_DIR="/tmp/a2e_av6cam_data"
PAD_TO_LEN=${PAD_TO_LEN:-3584}
SUP_TAIL=${SUP_TAIL:-256}
RES="$HOME/a2e-av-results"
CACHE="$HOME/cache"
mkdir -p "$RES" "$CACHE/torch_tpu" "$CACHE/hf"

case "$MACHINE_TYPE" in
  *4t*)
    RUN_PREFIX="tpu_v6e4_av6cam"
    TPU_NAME_LABEL="Cloud TPU v6e-4"
    ;;
  *)
    RUN_PREFIX="tpu_v6e1_av6cam"
    TPU_NAME_LABEL="Cloud TPU v6e-1"
    ;;
esac

log() { echo "$(date -u +%FT%TZ) $*"; }

if ! command -v docker >/dev/null 2>&1; then
  log "Installing docker.io..."
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker.io
  sudo systemctl enable --now docker
fi

log "Pulling $IMAGE..."
sudo docker pull -q "$IMAGE" || { log "ERROR: docker pull failed"; exit 1; }

sudo docker rm -f a2e-av-tpu >/dev/null 2>&1 || true
log "Starting TorchTPU container ($TPU_NAME_LABEL)..."
sudo docker run -d --name a2e-av-tpu --privileged --net host --shm-size 36g \
  -v /dev/shm:/dev/shm \
  -v "$HOME/repo:/repo" \
  -v "$RES:/results" \
  -v "$CACHE:/cache" \
  -e TORCH_TPU_COMPILATION_CACHE_DIR=/cache/torch_tpu \
  -e HF_HOME=/cache/hf \
  -e HF_XET_HIGH_PERFORMANCE=1 \
  -e PYTHONPATH=/repo/src \
  -e TPU_NAME_LABEL="$TPU_NAME_LABEL" \
  -w /repo \
  --entrypoint sleep "$IMAGE" infinity || { log "ERROR: docker run failed"; exit 1; }

X() { sudo docker exec a2e-av-tpu bash -lc "$*"; }

log "Checking base Torch + TorchTPU inside container..."
X "python3 -c 'import torch, torch_tpu; print(\"torch\", torch.__version__, \"tpu\", getattr(torch_tpu, \"__version__\", \"ok\"), \"dev\", torch.device(\"tpu\"))'" \
  || { log "ERROR: TorchTPU check failed"; exit 1; }

log "Installing transformers==5.17.0, hydra-core, einops, scipy, and alpamayo2-edge (preserving torch/torch_tpu)..."
sudo docker exec -i a2e-av-tpu python3 - <<'PYEOF' || { log "ERROR: pin generation failed"; exit 1; }
import importlib.metadata as m
pins = []
for pkg in ("torch", "torch-tpu", "torch_tpu", "libtpu", "numpy"):
    try:
        pins.append(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
with open("/tmp/tpu_pins.txt", "w") as f:
    f.write("\n".join(pins) + "\n")
print("Pinned container packages:", pins)
PYEOF
X "pip install -q --no-deps 'transformers==5.17.0' 'huggingface-hub>=1.0,<2' 'safetensors>=0.8.0' 'tokenizers>=0.23' 'hf-transfer' 'pillow>=11.0' 'pyarrow>=18.0' 'einops>=0.8.1' 'scipy>=1.16.0'" \
  || { log "ERROR: base pip install failed"; exit 1; }
X "pip install -q -c /tmp/tpu_pins.txt 'hydra-core>=1.3.2'" \
  || { log "ERROR: hydra-core pip install failed"; exit 1; }
X "pip install -q --no-deps 'git+https://github.com/NVlabs/alpamayo2-edge.git@${A2E_AV_REV}'" \
  || { log "ERROR: alpamayo2-edge pip install failed"; exit 1; }
sudo docker exec -i a2e-av-tpu python3 - <<'PYEOF' || { log "ERROR: alpamayo2-edge transitive deps install failed"; exit 1; }
import importlib.metadata as m, re, subprocess, sys
skip = re.compile(
    r"^(torch|torchvision|torchaudio|torch[-_]tpu|libtpu|transformers|numpy|scipy|pillow|pyarrow|triton|flash[-_]attn|nvidia|cuda|xformers|deepspeed|bitsandbytes|accelerate)\b",
    re.I,
)
missing = []
for r in (m.requires("alpamayo2-edge") or []):
    if "extra ==" in r:
        continue
    spec = r.split(";")[0].strip()
    if not spec or skip.match(spec):
        continue
    pkg_name = re.split(r"[<>=!~\s\[]", spec, maxsplit=1)[0]
    try:
        m.version(pkg_name)
    except m.PackageNotFoundError:
        missing.append(spec)
print("Installing remaining alpamayo2-edge non-torch deps:", missing)
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-c", "/tmp/tpu_pins.txt", *missing])
PYEOF
sudo docker exec -i a2e-av-tpu python3 - <<'PYEOF' || { log "ERROR: import verification failed"; exit 1; }
import torch, torch_tpu, transformers, einops, scipy, hydra, omegaconf, PIL, alpamayo2_edge
from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge
import a2e_bench.av.trainer, a2e_bench.av.dataset, a2e_bench.av.dense_forward
print(
    "READY torch", torch.__version__,
    "dev", torch.device("tpu"),
    "transformers", transformers.__version__,
    "hydra", hydra.__version__,
    "scipy", scipy.__version__,
    "einops", einops.__version__,
)
PYEOF

log "Downloading $MODEL_REPO@$MODEL_REV to $MODEL_DIR..."
X "python3 -c \"from huggingface_hub import snapshot_download; snapshot_download('$MODEL_REPO', revision='$MODEL_REV', local_dir='$MODEL_DIR', max_workers=16)\" && du -sh $MODEL_DIR" \
  || { log "ERROR: model download failed"; exit 1; }

# 1. Fail-fast baseline: MB=1, vision+LLM+expert grad_ckpt, GBS=16, eager
log "Running $TPU_NAME_LABEL AV benchmark 1 (fail-fast): MB=1 + full grad_ckpt, pad=$PAD_TO_LEN, GBS=16 (eager)..."
if ! X "python3 -m a2e_bench.av.trainer \
  --run-name ${RUN_PREFIX}_dense_mb1_gc_gbs16 \
  --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
  --model-dir $MODEL_DIR --data-dir $DATA_DIR \
  --micro-batch-size 1 --global-batch-size 16 --steps 10 --bench-warmup-steps 2 \
  --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
  --out-json /results/${RUN_PREFIX}_dense_mb1_gc_gbs16.json"; then
  log "ERROR: fail-fast config (${RUN_PREFIX}_dense_mb1_gc_gbs16) failed — aborting to avoid wasting TPU time."
  exit 1
fi

# 2. Compiled MB=1, GBS=16
MB1_COMPILE_OK=0
log "Running $TPU_NAME_LABEL AV benchmark 2: MB=1 + full grad_ckpt + torch.compile, pad=$PAD_TO_LEN, GBS=16..."
if X "python3 -m a2e_bench.av.trainer \
  --run-name ${RUN_PREFIX}_dense_mb1_gc_compile_gbs16 \
  --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
  --model-dir $MODEL_DIR --data-dir $DATA_DIR \
  --micro-batch-size 1 --global-batch-size 16 --steps 10 --bench-warmup-steps 2 \
  --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
  --out-json /results/${RUN_PREFIX}_dense_mb1_gc_compile_gbs16.json"; then
  MB1_COMPILE_OK=1
else
  log "WARN: mb1_gc_compile_gbs16 failed (continuing)"
fi

# 3. MB=2 HBM/MXU scaling probe (eager)
MB2_OK=0
log "Running $TPU_NAME_LABEL AV benchmark 3: MB=2 + full grad_ckpt, pad=$PAD_TO_LEN, GBS=16 (eager HBM probe)..."
if X "python3 -m a2e_bench.av.trainer \
  --run-name ${RUN_PREFIX}_dense_mb2_gc_gbs16 \
  --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
  --model-dir $MODEL_DIR --data-dir $DATA_DIR \
  --micro-batch-size 2 --global-batch-size 16 --steps 8 --bench-warmup-steps 2 \
  --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
  --out-json /results/${RUN_PREFIX}_dense_mb2_gc_gbs16.json"; then
  MB2_OK=1
else
  log "WARN: mb2_gc_gbs16 failed (expected if 23,136 patches + L=$PAD_TO_LEN exceeds 32 GB HBM)"
fi

# 4. MB=2 compiled probe (only if MB=2 eager fit)
MB2_COMPILE_OK=0
if [ "$MB2_OK" = "1" ]; then
  log "Running $TPU_NAME_LABEL AV benchmark 4: MB=2 + full grad_ckpt + torch.compile, pad=$PAD_TO_LEN, GBS=16..."
  if X "python3 -m a2e_bench.av.trainer \
    --run-name ${RUN_PREFIX}_dense_mb2_gc_compile_gbs16 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
    --model-dir $MODEL_DIR --data-dir $DATA_DIR \
    --micro-batch-size 2 --global-batch-size 16 --steps 8 --bench-warmup-steps 2 \
    --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
    --out-json /results/${RUN_PREFIX}_dense_mb2_gc_compile_gbs16.json"; then
    MB2_COMPILE_OK=1
  else
    log "WARN: mb2_gc_compile_gbs16 failed (continuing)"
  fi
fi

# 5. Direct measured official AV GBS=64 on the best working config (compiled preferred, eager fallback)
if [ "$MB2_COMPILE_OK" = "1" ]; then
  log "Running $TPU_NAME_LABEL AV benchmark 5: MB=2 + grad_ckpt + torch.compile, pad=$PAD_TO_LEN, GBS=64 (official AV GBS)..."
  X "python3 -m a2e_bench.av.trainer \
    --run-name ${RUN_PREFIX}_dense_mb2_gc_compile_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
    --model-dir $MODEL_DIR --data-dir $DATA_DIR \
    --micro-batch-size 2 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
    --out-json /results/${RUN_PREFIX}_dense_mb2_gc_compile_gbs64.json" || log "WARN: mb2_gc_compile_gbs64 failed"
elif [ "$MB1_COMPILE_OK" = "1" ]; then
  log "Running $TPU_NAME_LABEL AV benchmark 5: MB=1 + grad_ckpt + torch.compile, pad=$PAD_TO_LEN, GBS=64 (official AV GBS)..."
  X "python3 -m a2e_bench.av.trainer \
    --run-name ${RUN_PREFIX}_dense_mb1_gc_compile_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt --compile \
    --model-dir $MODEL_DIR --data-dir $DATA_DIR \
    --micro-batch-size 1 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
    --out-json /results/${RUN_PREFIX}_dense_mb1_gc_compile_gbs64.json" || log "WARN: mb1_gc_compile_gbs64 failed"
elif [ "$MB2_OK" = "1" ]; then
  log "Running $TPU_NAME_LABEL AV benchmark 5 (eager fallback): MB=2 + grad_ckpt, pad=$PAD_TO_LEN, GBS=64 (official AV GBS)..."
  X "python3 -m a2e_bench.av.trainer \
    --run-name ${RUN_PREFIX}_dense_mb2_gc_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
    --model-dir $MODEL_DIR --data-dir $DATA_DIR \
    --micro-batch-size 2 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
    --out-json /results/${RUN_PREFIX}_dense_mb2_gc_gbs64.json" || log "WARN: mb2_gc_gbs64 failed"
else
  log "Running $TPU_NAME_LABEL AV benchmark 5 (eager fallback): MB=1 + grad_ckpt, pad=$PAD_TO_LEN, GBS=64 (official AV GBS)..."
  X "python3 -m a2e_bench.av.trainer \
    --run-name ${RUN_PREFIX}_dense_mb1_gc_gbs64 \
    --backend tpu --mode dense --optimizer host_adamw --grad-ckpt \
    --model-dir $MODEL_DIR --data-dir $DATA_DIR \
    --micro-batch-size 1 --global-batch-size 64 --steps 5 --bench-warmup-steps 1 \
    --pad-to-len $PAD_TO_LEN --sup-tail $SUP_TAIL --prebatch --num-workers 0 \
    --out-json /results/${RUN_PREFIX}_dense_mb1_gc_gbs64.json" || log "WARN: mb1_gc_gbs64 failed"
fi

log "ALL_TPU_AV_RUNS_DONE"
ls -la "$RES"
