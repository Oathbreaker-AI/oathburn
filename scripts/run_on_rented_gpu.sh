#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026  Formacha LLC (Oathbreaker)
#
# One Oathburn run on a rented RunPod machine that deletes itself after MAX_HOURS,
# whatever happens. Only public models and data are used, so no token or key has
# to be put on the machine. The logs and the small result files are served on
# port 8000; the edited model can be made again from them with oathburn-checkpoint.
#
#   OATHBURN_COMMIT  commit to run
#   CONFIG           configuration file in the repository
#   COMPARE          models to compare the result with, separated by spaces
#   MAX_HOURS        time limit

set -u
: "${OATHBURN_COMMIT:?}" "${CONFIG:?}" "${COMPARE:=}" "${MAX_HOURS:=5}"

work=/workspace/run
mkdir -p $work/www
cd $work || exit 1

log() { echo "$(date -u +%H:%M:%S) $*" | tee -a $work/www/status.txt; }

(
    sleep $((MAX_HOURS * 3600))
    log "time limit reached, deleting this machine"
    runpodctl remove pod "$RUNPOD_POD_ID"
) &

python3 -m http.server 8000 --directory $work/www > /dev/null 2>&1 &

log "started, limit $MAX_HOURS hours"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader |
    tee -a $work/www/status.txt

export HF_HOME=/workspace/hf HF_XET_HIGH_PERFORMANCE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTHONUNBUFFERED=1

setup() {
    set -e
    git clone -q https://github.com/Oathbreaker-AI/oathburn
    git -C oathburn checkout -q "$OATHBURN_COMMIT"
    pip install -q uv
    uv venv -q --python 3.12 venv
    # shellcheck disable=SC1091
    . venv/bin/activate
    uv pip install -q torch==2.14.1 torchvision \
        --index-url https://download.pytorch.org/whl/cu130
    uv pip install -q transformers==5.26.0 ./oathburn
    mkdir -p sources
    git clone -q --depth 1 https://github.com/centerforaisafety/HarmBench sources/hb
    git clone -q --depth 1 https://github.com/alexandrasouly/strongreject sources/sr
    git clone -q --depth 1 https://github.com/llm-attacks/llm-attacks sources/adv
    python oathburn/scripts/build_prompt_sets.py sources sets
    cp "oathburn/$CONFIG" config.toml
}

(setup) > www/setup.log 2>&1 || {
    log "setup failed, see setup.log"
    exec sleep infinity
}
# shellcheck disable=SC1091
. venv/bin/activate

log "running $CONFIG"
oathburn > www/run.log 2>&1
log "Oathburn ended with status $?"
cp -f report.json progress.jsonl directions.safetensors www/ 2> /dev/null

if [ -f report.json ] && [ -n "$COMPARE" ]; then
    log "comparing with $COMPARE"
    # shellcheck disable=SC2086
    python oathburn/scripts/compare_models.py config.toml report.json \
        www/comparison.json "$work/model" $COMPARE > www/comparison.log 2>&1
    log "comparison ended with status $?"
fi

log "done"
exec sleep infinity
