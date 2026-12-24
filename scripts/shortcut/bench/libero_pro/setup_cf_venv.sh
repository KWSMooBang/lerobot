#!/usr/bin/env bash
# LIBERO-CF client environment (PSG's CF-S / CF-O / CF-OOD blocks, psg_block_cf adapter). Same stack as the
# LIBERO-PRO venv (setup_venv.sh): Python 3.12, robosuite 1.4.0, mujoco 3.8.1, bddl 1.0.1, LIBERO-CF's own `libero`
# package (yuffish/LIBERO-CF @ $LIBERO_CF_SHA, MIT; new objects + condition files) on sys.path, its own libero_config.
#   setup_cf_venv.sh [--dir /data3/woosung/envs/libero_cf] [--no-render-fix]
set -euo pipefail
LIBERO_CF_SHA=${LIBERO_CF_SHA:-8280a500a01f7f7d45efe202cb416ca362aa8c1a}
DIR=/data3/woosung/envs/libero_cf; RENDER_FIX=1
while [ $# -gt 0 ]; do
  case "$1" in --dir) DIR=$2; shift ;; --no-render-fix) RENDER_FIX=0 ;; *) echo "unknown arg: $1" >&2; exit 1 ;; esac
  shift
done
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$DIR/libero_cf_src; VENV=$DIR/libero_cf; LIB=$SRC/libero/libero
note() { echo "[libero_cf setup] $*"; }
mkdir -p "$DIR"
[ -d "$SRC/.git" ] || git clone --quiet https://github.com/yuffish/LIBERO-CF.git "$SRC"
[ "$(git -C "$SRC" rev-parse HEAD)" = "$LIBERO_CF_SHA" ] || git -C "$SRC" checkout --quiet "$LIBERO_CF_SHA"
[ -x "$VENV/bin/python" ] || uv venv --quiet "$VENV" --python 3.12
note "install packages into $VENV"
uv pip install --quiet --python "$VENV/bin/python" \
  robosuite==1.4.0 mujoco==3.8.1 bddl==1.0.1 numpy==2.2.6 gym==0.26.2 pyyaml easydict termcolor future \
  cloudpickle matplotlib opencv-python-headless imageio imageio-ffmpeg msgpack websockets pytest
SITE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "$SRC" >"$SITE/libero_cf_src.pth"
mkdir -p "$VENV/libero_config"
cat >"$VENV/libero_config/config.yaml" <<EOC
assets: $LIB/assets
bddl_files: $LIB/bddl_files
benchmark_root: $LIB
datasets: $LIB/../datasets
init_states: $LIB/init_files
EOC
if [ "$RENDER_FIX" = 1 ]; then "$VENV/bin/python" "$HERE/../render_fix.py" apply --assets "$LIB/assets"; fi
echo "libero-cf-${LIBERO_CF_SHA:0:8}" >"$SRC/SC_VERSION"
note "done: $(du -sh "$VENV" | cut -f1) venv, $(du -sh "$SRC" | cut -f1) source"
