#!/usr/bin/env bash
# V15 imitation training, from nothing to five kept epochs. Every stage goes on where it was stopped.
#
#   export WORK=/big/disk/v15 GPUS=0,1 TABLES=/path/v15_game_tables.tar.gz
#   bash scripts/v15_bc.sh data      make the training files (CPU only)
#   bash scripts/v15_bc.sh try       300 steps on whatever is there: speed, memory, does it run
#   bash scripts/v15_bc.sh train     5 epochs -> $WORK/runs/bc1/epoch1.pt .. epoch5.pt
#   bash scripts/v15_bc.sh more      1 more epoch from $WORK/runs/bc1/epoch5.pt, which knew nothing of the held key
#                                    -> $WORK/runs/bc2/epoch1.pt. The training files stay as they are.
#   bash scripts/v15_bc.sh           data, then train
#
# More settings, all optional:
#   JOBS=64            processes for `data` (default: all CPUs)        HAVE=/data/blocks  blocks that are already here
#   PART=0/4           this machine makes every 4th block              RUN=bc1            name of the run
#   EPOCHS=5 BATCH=1280 (all cards together) LR=9e-4 WARM=600          MAKERS=8           data processes per card
#   DATA_FORMAT=zst    .skz zstd-1 raw-packed (~4x faster load)        COMPILE=1          enable torch.compile
#   EVAL_BATCH=16      batched validation seats per char               CHECK_FINITE=50    grad finiteness sync cadence
#   PARTIAL=1          train before all blocks are made
#   FROM=/path/x.pt    `more`: another checkpoint to begin with; `more` has its own defaults RUN=bc2 EPOCHS=1 LR=6e-4
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
stage=${1:-all}
: "${WORK:?set WORK to a directory with about 500 GB free}"
if [ "$stage" = more ]; then
    FROM=${FROM:-$WORK/runs/bc1/epoch5.pt} RUN=${RUN:-bc2} EPOCHS=${EPOCHS:-1} LR=${LR:-6e-4} WARM=${WARM:-300}
    [ -f "$FROM" ] || { echo "not there: $FROM (set FROM)"; exit 1; }
fi
PY=${PY:-python3} RUN=${RUN:-bc1} EPOCHS=${EPOCHS:-5} BATCH=${BATCH:-1280} LR=${LR:-9e-4} WARM=${WARM:-600} VAL=${VAL:-200}
DATA_FORMAT=${DATA_FORMAT:-${SOKU_DATA_FORMAT:-zst}}
EVAL_BATCH=${EVAL_BATCH:-16}
CHECK_FINITE=${CHECK_FINITE:-50}
COMPILE=${COMPILE:-1}
MAKERS=${MAKERS:-8}
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUTF8=1 SOKU_DATA_FORMAT="$DATA_FORMAT"
export SOKU_FAST_GRU="${SOKU_FAST_GRU:-sidebyside}"
export SOKU_TRITON_GRU="${SOKU_TRITON_GRU:-1}"
export SOKU_GRU_CUDAGRAPH="${SOKU_GRU_CUDAGRAPH:-1}"
mkdir -p "$WORK"

say() { printf '\n== %s\n' "$*"; }

check() {
    local t missing=0
    for t in tables_v13.npz tables_v14.npz tables_v14_1.npz tables_v15.npz game_knowledge_v2.npz obj_action_index_v1.json \
             object_activation_v2.json object_triggers_v1.json; do
        [ -f "python/soku_ai/$t" ] || missing=1
    done
    if [ $missing = 1 ]; then
        : "${TABLES:?the game tables are not in python/soku_ai: set TABLES to v15_game_tables.tar.gz}"
        tar xzf "$TABLES" -C python/soku_ai
    fi
    "$PY" -c "import numpy, torch" || { echo "missing: $PY -m pip install torch numpy"; exit 1; }
    "$PY" -c "from soku_ai import bc_data_v15, model_v15 as M; M.ActorV15(); print('network', M.VERSION, 'is ready')"
}

blocks=(${HAVE:+--have "$HAVE"} ${FIRST:+--first "$FIRST"})

data() {
    say "data -> $WORK/data (format=$DATA_FORMAT)"
    if [ "$DATA_FORMAT" = "zst" ] || ! { [ -n "${HAVE:-}" ] && ! compgen -G "$HAVE/*/*.npy.zst" > /dev/null; }; then
        "$PY" -c "import zstandard" || { echo "missing: $PY -m pip install zstandard huggingface_hub"; exit 1; }
    fi
    "$PY" scripts/v15_make_data.py "$WORK" ${blocks[@]+"${blocks[@]}"} ${JOBS:+--jobs "$JOBS"} --format "$DATA_FORMAT" --part "${PART:-0/1}"
}

learn() {   # name, then more arguments
    : "${GPUS:?set GPUS to the cards that are free, for example GPUS=0,1,2,3,4,5,6,7}"
    export CUDA_VISIBLE_DEVICES=$GPUS
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    local out="$WORK/runs/$1" cards extra=()
    cards=$(tr ',' '\n' <<< "$GPUS" | grep -c .)
    shift
    [ "$COMPILE" = "1" ] && extra+=(--compile)
    mkdir -p "$out"
    say "$cards card(s) -> $out"
    "$PY" -m torch.distributed.run --standalone --nproc-per-node "$cards" --max-restarts 3 -m soku_ai.bc_v15 "$WORK/data" "$out" \
        --device cuda --bf16 --batch "$BATCH" --chunk 128 --lr "$LR" --warm "$WARM" --threads 4 --makers "$MAKERS" --loaders 2 \
        --eval-batch "$EVAL_BATCH" --check-finite-every "$CHECK_FINITE" "${extra[@]}" "$@" 2>&1 | tee -a "$out/console.txt"
}

train() {
    [ -n "${PARTIAL:-}" ] || "$PY" scripts/v15_make_data.py "$WORK" ${blocks[@]+"${blocks[@]}"} --check
    learn "$RUN" --epochs "$EPOCHS" --val-seats "$VAL" --eval-every "${EVAL_EVERY:-5000}" --save-every 500 --resume "$@"
}

check
case $stage in
    data)  data ;;
    try)   learn "try-$(date +%m%d-%H%M%S)" --steps "${STEPS:-300}" --val-seats 20 --eval-every 100000 --save-every 100000 ;;
    train) train ;;
    more)  train --init "$FROM" --eval-every "${EVAL_EVERY:-1000}" ;;
    all)   data; train ;;
    *)     echo "data, try, train, more or nothing"; exit 1 ;;
esac
