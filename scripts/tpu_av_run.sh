#!/bin/bash
# Safe GCP Cloud TPU v6e runner for 6-camera AV SFT (nvidia/Alpamayo2-Edge)
# in project tpu-builders-509006.
#
# Creates a temporary Spot (or Flex-start) ct6e-standard-1t VM, runs
# scripts/tpu_av_remote.sh, pulls results/tpu_v6e1_av6cam_*.json and
# results/tpu_av_remote.log back locally, and ALWAYS deletes the VM on exit.
#
# Usage:
#   bash scripts/tpu_av_run.sh                       # preflight only
#   ALLOW_CREATE=1 bash scripts/tpu_av_run.sh        # provision, run, pull results, delete VM
set -uo pipefail

PROJECT=${PROJECT:-tpu-builders-509006}
MACHINE_TYPE=${MACHINE_TYPE:-ct6e-standard-1t}
ZONES=${ZONES:-"us-east1-d us-east5-a us-east5-b europe-west4-a us-central1-b"}
PROVISIONING=${PROVISIONING:-SPOT}
MAX_RUN=${MAX_RUN:-2h}
NAME=${NAME:-a2e-av-tpu-$(date -u +%m%d%H%M)}
HERE=$(cd "$(dirname "$0")/.." && pwd)
G="--project=$PROJECT --quiet"
CREATED=""
CHOSEN_ZONE=""

log() { echo "$(date -u +%FT%TZ) $*"; }

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [ -n "$CREATED" ] && [ -n "$CHOSEN_ZONE" ]; then
    log "Pulling AV results from $NAME ($CHOSEN_ZONE)..."
    mkdir -p "$HERE/results"
    gcloud compute ssh "$NAME" --zone="$CHOSEN_ZONE" $G \
      --command 'tar czf - -C ~/a2e-av-results . 2>/dev/null || true' \
      | tar xzf - -C "$HERE/results" 2>/dev/null || true
    gcloud compute ssh "$NAME" --zone="$CHOSEN_ZONE" $G \
      --command 'cat ~/a2e-av-remote.log 2>/dev/null || true' > "$HERE/results/tpu_av_remote.log" 2>/dev/null || true
    log "Deleting VM $NAME in $CHOSEN_ZONE..."
    for i in 1 2 3 4; do
      gcloud compute instances delete "$NAME" --zone="$CHOSEN_ZONE" $G && break
      sleep $((3 * i))
    done
  fi
  exit $rc
}

log "Preflight check on $PROJECT..."
INST=$(gcloud compute instances list $G --filter='machineType~ct6e' --format='value(name,zone,status)')
TPUS=$(gcloud compute tpus tpu-vm list --zone=- $G --format='value(name,zone,state)')
log "Existing ct6e instances: ${INST:-none} | TPU VMs: ${TPUS:-none}"
if [ -n "$INST$TPUS" ]; then
  log "Refusing to create while existing TPU resources exist."
  exit 3
fi
if [ "${ALLOW_CREATE:-0}" != "1" ]; then
  log "Preflight clean. Re-run with ALLOW_CREATE=1 to create $MACHINE_TYPE."
  exit 0
fi

trap cleanup EXIT INT TERM

for z in $ZONES; do
  log "Attempting $PROVISIONING $MACHINE_TYPE in $z..."
  if [ "$PROVISIONING" = "SPOT" ]; then
    PFLAGS="--provisioning-model=SPOT --max-run-duration=$MAX_RUN"
  else
    PFLAGS="--provisioning-model=FLEX_START --max-run-duration=$MAX_RUN --request-valid-for-duration=1800s"
  fi
  # shellcheck disable=SC2086
  if gcloud compute instances create "$NAME" --zone="$z" $G \
    --machine-type="$MACHINE_TYPE" $PFLAGS --instance-termination-action=DELETE \
    --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
    --image-project=ubuntu-os-accelerator-images \
    --boot-disk-size=200GB --scopes=cloud-platform --labels=owner=a2e-bench,task=av6cam; then
    CREATED=1
    CHOSEN_ZONE="$z"
    log "Created $NAME in $CHOSEN_ZONE!"
    break
  fi
done

if [ -z "$CREATED" ]; then
  log "Failed to create $MACHINE_TYPE in any zone: $ZONES"
  exit 4
fi

log "Waiting for SSH..."
SSH_OK=0
for i in $(seq 1 30); do
  if gcloud compute ssh "$NAME" --zone="$CHOSEN_ZONE" $G --command true >/dev/null 2>&1; then
    SSH_OK=1
    break
  fi
  sleep 8
done
if [ "$SSH_OK" != "1" ]; then
  log "ERROR: SSH did not become ready on $NAME ($CHOSEN_ZONE)."
  exit 5
fi

log "Uploading repo to $NAME..."
COPYFILE_DISABLE=1 tar czf - -C "$HERE" src scripts pyproject.toml | \
  gcloud compute ssh "$NAME" --zone="$CHOSEN_ZONE" $G --command 'mkdir -p ~/repo && tar xzf - -C ~/repo'

log "Starting scripts/tpu_av_remote.sh (MACHINE_TYPE=$MACHINE_TYPE)..."
gcloud compute ssh "$NAME" --zone="$CHOSEN_ZONE" $G \
  --command "bash -o pipefail -c \"MACHINE_TYPE='$MACHINE_TYPE' bash ~/repo/scripts/tpu_av_remote.sh 2>&1 | tee ~/a2e-av-remote.log\""
REMOTE_RC=$?

log "Remote AV script finished (rc=$REMOTE_RC)."
exit $REMOTE_RC
