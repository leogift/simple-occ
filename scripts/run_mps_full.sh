#!/usr/bin/env bash
#---------------------------------------------------------------------------------------#
# Train + validate + export on MPS or CUDA, driven by the config file.                 #
#---------------------------------------------------------------------------------------#
# Usage -- counted in EPOCHS, not iterations:
#   scripts/run_mps_full.sh                          # 60 epochs (config defines the rest)
#   scripts/run_mps_full.sh 100                      # custom epoch count
#   MAX_EPOCHS=10 scripts/run_mps_full.sh 60         # chunked: stop after 10 of 60
#   MAX_STEPS=300 scripts/run_mps_full.sh            # raw-step escape hatch
#   FRESH=1 scripts/run_mps_full.sh                  # move the old run aside, start clean
#   OVERFIT=4 scripts/run_mps_full.sh                # convergence smoke test (NOT metrics)
#   DATA_ROOT=/path/to/v1.0-mini scripts/run_mps_full.sh
#   TRAIN_DEVICE=cuda scripts/run_mps_full.sh 60      # Linux CUDA (use VENV_DIR or --no-venv)
#   CONFIG=projects/configs/gsdocc_edge_regnet_next.py scripts/run_mps_full.sh 60
#   scripts/run_mps_full.sh --no-venv 200            # reuse the current interpreter
#
# Both the trainer and the exporter are driven by
#   projects/configs/gsdocc_edge_regnet.py
# via --from-config. That is deliberate: the model geometry and every switch
# (height_fusion / z_mix_level / z_feat_per_layer / temporal_frames) used to be
# repeated as flags here, and the copies silently drifted from the config twice.
#
# Everything printed is also written to $OUT_DIR/console.log, so a single file
# can be handed back for diagnosis. Progress lines are one line each:
#   it=  40/2000 lr=1.82e-04 3.10s/it eta=101m | total_bal=10.398 |
#   raw ce=0.120 sem=6.900 ... | w ce=10.51 sem=0.17 ... | mem 1.90/2.10GB
#
# Set LOG_EVERY (default 10) to change the cadence.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

CONFIG="${CONFIG:-projects/configs/gsdocc_edge_regnet.py}"

# MPS has no kernel for a few ops (3-D pooling, some pad/gather forms). Without
# this the first missing kernel raises instead of falling back to CPU.
export PYTORCH_ENABLE_MPS_FALLBACK=1
# stdout is a pipe here (tee), so Python block-buffers and console.log stays
# empty for thousands of lines. Unbuffered = every progress line lands at once.
export PYTHONUNBUFFERED=1

NO_VENV=0
if [[ "${1:-}" == "--no-venv" ]]; then NO_VENV=1; shift; fi
EPOCHS="${1:-60}"
MAX_EPOCHS="${MAX_EPOCHS:-}"
MAX_STEPS="${MAX_STEPS:-}"
VAL_EPOCHS="${VAL_EPOCHS:-2}"
CKPT_EPOCHS="${CKPT_EPOCHS:-1}"
LOG_EVERY="${LOG_EVERY:-10}"
OVERFIT="${OVERFIT:-0}"
ACCUM="${ACCUM:-4}"
# Optional warm start: load model weights from a checkpoint but start a fresh
# optimizer/schedule/EMA. Distinct from resume (which restores all state).
INIT_CKPT="${INIT_CKPT:-}"
# Warm starts re-enter a converged loss surface: 1e-4 there spends the first
# epochs undoing the checkpoint. Default to half the fresh-start LR; an explicit
# LR=... still wins.
LR="${LR:-$([[ -n "$INIT_CKPT" ]] && echo 5e-5 || echo 1e-4)}"

DATA_ROOT="${DATA_ROOT:-$HOME/Downloads/v1.0-mini}"
GT_ROOT="${GT_ROOT:-$DATA_ROOT/gts}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/work_dirs/gsdocc_edge_mps}"
TRAIN_DEVICE="${TRAIN_DEVICE:-auto}"
export TRAIN_DEVICE
# Override the interpreter/venv on a CUDA host, e.g.
#   VENV_DIR=.venv-cuda scripts/run_mps_full.sh 60
#   --no-venv PYTHON=/path/to/cuda/python scripts/run_mps_full.sh 60
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv-mps}"

if [[ ! -f "$DATA_ROOT/v1.0-mini/sample.json" ]]; then
  echo "ERROR: $DATA_ROOT does not look like a nuScenes root" >&2
  echo "       set DATA_ROOT=/path/to/v1.0-mini" >&2
  exit 1
fi
if [[ ! -d "$GT_ROOT" ]]; then
  echo "ERROR: GT directory not found: $GT_ROOT" >&2
  exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "ERROR: config not found: $CONFIG" >&2
  exit 1
fi

PY="${PYTHON:-python3}"
if [[ "$NO_VENV" -eq 0 ]]; then
  if [[ ! -d "$VENV_DIR" ]]; then
    echo "== creating $VENV_DIR (first run only)"
    "$PY" -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install -q --upgrade pip
    "$VENV_DIR/bin/python" -m pip install -q torch torchvision onnx onnxruntime numpy pillow
  fi
  PY="$VENV_DIR/bin/python"
fi

echo "== interpreter: $PY"
"$PY" - <<'PY'
import os, sys, torch, torchvision
mps_backend = getattr(torch.backends, 'mps', None)
mps_ok = bool(mps_backend is not None and mps_backend.is_available())
cuda_ok = bool(torch.cuda.is_available())
want = (os.environ.get('TRAIN_DEVICE') or 'auto').strip().lower()
print('torch %s | torchvision %s | cuda %s | mps %s | target %s'
      % (torch.__version__, torchvision.__version__,
         torch.version.cuda, mps_ok, want))
if want not in ('auto', 'mps', 'cuda', 'cpu'):
    sys.exit('TRAIN_DEVICE must be auto/mps/cuda/cpu, got %r' % want)
if want == 'mps' and not mps_ok:
    sys.exit('TRAIN_DEVICE=mps but torch reports no MPS backend')
if want == 'cuda' and not cuda_ok:
    sys.exit('TRAIN_DEVICE=cuda but torch.cuda.is_available() is false')
if want == 'auto' and not (mps_ok or cuda_ok):
    if os.environ.get('ALLOW_CPU') == '1':
        print('WARNING: no MPS/CUDA, continuing on CPU because ALLOW_CPU=1')
    else:
        sys.exit('No MPS or CUDA backend. Set TRAIN_DEVICE=cpu or ALLOW_CPU=1 '
                 'to run on CPU explicitly.')
PY

# A checkpoint from a previous geometry (different ch/bev/dz/temporal/...) cannot
# be resumed; FRESH=1 moves the old run aside instead of failing.
if [[ "${FRESH:-0}" == "1" && -d "$OUT_DIR" ]]; then
  STAMP="$(date +%Y%m%d-%H%M%S)"
  mv "$OUT_DIR" "${OUT_DIR}.bak-${STAMP}"
  echo "== FRESH=1: moved the previous run to ${OUT_DIR}.bak-${STAMP}"
fi
mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/console.log"
echo "== console log: $LOG"

# Epoch-based sizing: the trainer converts --epochs into optimizer steps once it
# knows the split (steps_per_epoch = ceil(len(train)/accum)), so the numbers in
# this script never depend on the dataset size.
TRAIN_ARGS=(--from-config "$CONFIG"
            --data-root "$DATA_ROOT" --gt-root "$GT_ROOT"
            --out-dir "$OUT_DIR" --device "$TRAIN_DEVICE" --pretrained
            --epochs "$EPOCHS" --accum "$ACCUM" --lr "$LR"
            --log-every "$LOG_EVERY"
            --val-every-epochs "$VAL_EPOCHS" \
            --val-samples "${VAL_SAMPLES:-40}" --val-scenes "${VAL_SCENES:-0}"
            --ckpt-every-epochs "$CKPT_EPOCHS")
[[ -n "$MAX_EPOCHS" ]] && TRAIN_ARGS+=(--max-epochs "$MAX_EPOCHS")
# Escape hatch for smoke tests / smaller machines, e.g.
#   EXTRA_TRAIN_ARGS="--preset reduced --img-h 96 --img-w 256 --bev 40 --dz 8 --threads 2"
if [[ -n "${EXTRA_TRAIN_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  TRAIN_ARGS+=(${EXTRA_TRAIN_ARGS})
  echo "== extra train args: ${EXTRA_TRAIN_ARGS}"
fi
[[ -n "$MAX_STEPS" ]] && TRAIN_ARGS+=(--max-steps "$MAX_STEPS")
# Overfit diagnostic: the SAME N samples are used for train and val, so a KPI
# that stays flat means the model cannot fit them (bug), not that val is noisy.
if [[ "$OVERFIT" != "0" ]]; then
  TRAIN_ARGS+=(--overfit "$OVERFIT" --val-samples "$OVERFIT"
               --val-every-epochs "${OVERFIT_VAL_EPOCHS:-5}"
               --ckpt-every-epochs "${OVERFIT_CKPT_EPOCHS:-20}")
  echo "== OVERFIT $OVERFIT: same samples for train+val; suggested" \
       "MAX_STEPS=300 scripts/run_mps_full.sh 60"
fi
# A killed run leaves iter_*.pth but no latest.pth (that is written at exit), so
# looking only for latest.pth silently restarted a 32-epoch run from scratch.
if [[ -n "$INIT_CKPT" ]]; then
  TRAIN_ARGS+=(--init-ckpt "$INIT_CKPT")
  echo "== init weights from $INIT_CKPT (fresh optimizer/schedule/EMA)"
elif [[ "$OVERFIT" == "0" ]]; then
  RESUME_CKPT=""
  [[ -f "$OUT_DIR/latest.pth" ]] && RESUME_CKPT="$OUT_DIR/latest.pth"
  if [[ -z "$RESUME_CKPT" ]]; then
    # `|| true`: with `set -e` + `pipefail` an empty glob makes the pipeline
    # return non-zero, which kills the script before the trainer starts -- that
    # is the silent exit right after FRESH=1.
    RESUME_CKPT="$(ls -1 "$OUT_DIR"/iter_*.pth 2>/dev/null | sort -V | tail -1 || true)"
  fi
  if [[ -n "$RESUME_CKPT" ]]; then
    TRAIN_ARGS+=(--resume "$RESUME_CKPT")
    echo "== resuming from $RESUME_CKPT"
  fi
fi

EXPORT_ARGS=(--from-config "$CONFIG" --out-dir "$OUT_DIR/deploy" --target m57)
# Validation reports EMA weights; export the same weights by default. Set
# USE_EMA=0 only for an explicit raw-weight diagnostic export.
if [[ "${USE_EMA:-1}" == "1" ]]; then
  EXPORT_ARGS+=(--use-ema)
fi

TRAIN_RC=0
"$PY" tools/train_edge_mini.py "${TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG" || TRAIN_RC=${PIPESTATUS[0]}
if [[ "$TRAIN_RC" -eq 2 ]]; then
  echo >&2
  echo "ERROR: the trainer refused the checkpoint (geometry signature differs)." >&2
  echo "       FRESH=1 $0 $EPOCHS    # move the old run aside and start clean" >&2
  exit 2
elif [[ "$TRAIN_RC" -ne 0 ]]; then
  exit "$TRAIN_RC"
fi

# The exporter must build the SAME model as the trainer; --from-config is what
# guarantees it (the graph is checked against the requested switches inside the
# exporter as well).
EXPORT_RC=0
"$PY" tools/build_edge_deploy.py "${EXPORT_ARGS[@]}" \
  --checkpoint "$OUT_DIR/latest.pth" 2>&1 | tee -a "$LOG" || EXPORT_RC=${PIPESTATUS[0]}

echo >&2
echo "== artefacts" >&2
ls -lh "$OUT_DIR" | sed 's/^/   /' >&2
echo "   console log: $LOG" >&2
if [[ "$EXPORT_RC" -ne 0 ]]; then
  echo >&2
  echo "WARNING: the deploy gate FAILED (exit $EXPORT_RC). Training artefacts are" >&2
  echo "         still valid; see $OUT_DIR/deploy/deploy_manifest.json" >&2
  exit 3
fi
