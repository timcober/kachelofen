#!/usr/bin/env bash
# Run `python3 -m kachelofen ARGS...` inside an Apptainer image that can run a
# tt-metal build with ttnn, e.g. as the judge of the agent loop:
#
#   python -m kachelofen loop TASK --agent-cmd "..." --stages static,host,sim \
#       --sim-home DIR --judge-cmd contrib/apptainer-judge.sh
#
# Environment:
#   KACHELOFEN_IMAGE      the .sif image the build was made in (required)
#   KACHELOFEN_TT_METAL   the tt-metal tree with build/lib and ttnn (required)
#   KACHELOFEN_VENV       python venv made in that image (optional)
#   KACHELOFEN_CACHE      ttsim cache (python -m kachelofen sim fetch), bound read-only
#   KACHELOFEN_BINDS      extra binds, comma separated, apptainer syntax
#   KACHELOFEN_DEVICE     N of /dev/tenstorrent/N, the one chip of the device and
#                         speed stages; only this chip is bound and visible.
#                         Needs KACHELOFEN_CONTAIN=1
# The build's venv and library paths are absolute: inside the container
# the build must sit at the path it was built at (see KACHELOFEN_BINDS). Work, frozen and evidence folders
# must be under $HOME or /tmp (bound by apptainer by default).
set -euo pipefail
: "${KACHELOFEN_IMAGE:?set KACHELOFEN_IMAGE}"
: "${KACHELOFEN_TT_METAL:?set KACHELOFEN_TT_METAL}"
REPO=$(cd "$(dirname "$0")/.." && pwd)
M=$KACHELOFEN_TT_METAL
# If the build was copied to another host path, bind it to its original
# path with KACHELOFEN_BINDS (e.g. /data/build:/orig/build:ro) and give the original
# paths in KACHELOFEN_TT_METAL and KACHELOFEN_VENV; they are then not bound twice.
binds=(--bind "$REPO:$REPO:ro")
if [[ -d "$M" ]]; then
  binds+=(--bind "$M:$M:ro")
fi
if [[ -n "${KACHELOFEN_VENV:-}" && -d "$KACHELOFEN_VENV" ]]; then
  binds+=(--bind "$KACHELOFEN_VENV:$KACHELOFEN_VENV:ro")
fi
if [[ -n "${KACHELOFEN_CACHE:-}" ]]; then
  binds+=(--bind "$KACHELOFEN_CACHE:$KACHELOFEN_CACHE:ro")
fi
# KACHELOFEN_CONTAIN=1: the container gets no $HOME, no host /tmp and no
# other host folders; only the folders this judge call names are bound
# (--out's folder read-write, the work and --frozen folders read-only),
# plus the build, caches, link farm and JIT cache below. Use it when the
# candidate comes from an agent: its tests run in here.
contain=()
a=("$@"); rw=(); ro=()
for ((i = 0; i < ${#a[@]}; i++)); do
  arg=${a[i]}
  case "$arg" in
    --) break ;;
    check) (( i == 0 )) || continue ;;  # a script may take "check" as data
    --frozen|--path|--out) ;;
    *) continue ;;
  esac
  path=${a[i+1]:-}
  if [[ -z "$path" || "$path" == -* ]]; then
    echo "usage: $arg requires a path" >&2
    exit 2
  fi
  if [[ "$arg" == --out ]]; then
    rw+=("$(dirname "$path")")
  else
    ro+=("$path")
  fi
  ((i += 1))
done
if [[ "${KACHELOFEN_CONTAIN:-0}" == 1 ]]; then
  contain=(--containall)
  for d in "${rw[@]}" "${ro[@]}"; do
    [[ "$d" == /* ]] || { echo "KACHELOFEN_CONTAIN needs absolute paths: $d" >&2; exit 2; }
  done
  for d in "${rw[@]}"; do binds+=(--bind "$d:$d"); done
  for d in "${ro[@]}"; do binds+=(--bind "$d:$d:ro"); done
fi
visible=()
if [[ -n "${KACHELOFEN_DEVICE:-}" ]]; then
  N=$KACHELOFEN_DEVICE
  [[ "$N" =~ ^[0-9]+$ ]] || { echo "KACHELOFEN_DEVICE must be one number: $N" >&2; exit 2; }
  # Without --contain the container gets the host's whole /dev, and a --bind of one node is mounted nodev on top of
  # it: every other chip can be opened and this one cannot (Apptainer 1.4.5, addUserbindsMount).
  [[ ${#contain[@]} -gt 0 ]] || { echo "KACHELOFEN_DEVICE needs KACHELOFEN_CONTAIN=1" >&2; exit 2; }
  SYS=${KACHELOFEN_SYSFS:-/sys/class/tenstorrent}
  # the PCI address, because a plain number is an index in bus order, not N
  BDF=$(basename "$(readlink -f "$SYS/tenstorrent!$N/device" || true)")
  [[ "$BDF" =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]$ ]] ||
    { echo "no PCI address for /dev/tenstorrent/$N" >&2; exit 2; }
  binds+=(--bind "/dev/tenstorrent/$N:/dev/tenstorrent/$N")
  if [[ -d /dev/hugepages-1G ]]; then
    binds+=(--bind /dev/hugepages-1G:/dev/hugepages-1G)
  fi
  # the speed stage reads the clock and the power of chip N under its number
  visible=(TT_VISIBLE_DEVICES="$BDF" KACHELOFEN_DEVICE="$N")
fi
IFS=',' read -r -a extra <<< "${KACHELOFEN_BINDS:-}"
for b in "${extra[@]}"; do
  [[ -n "$b" ]] && binds+=(--bind "$b")
done
path=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
py=python3
if [[ -n "${KACHELOFEN_VENV:-}" ]]; then
  path="$KACHELOFEN_VENV/bin:$path"
  py="$KACHELOFEN_VENV/bin/python3"
fi
# import ttnn writes into $TT_METAL_HOME/build/profiler/build_wasm/traces;
# the build is bound read-only. So TT_METAL_HOME is a writable link farm of
# the build, made inside the container (only there does $M exist), with a
# real traces/ folder; TT_METAL_RUNTIME_ROOT stays the build itself.
H=${KACHELOFEN_METAL_HOME:-$HOME/.cache/kachelofen/tt-metal-home}
[[ "${H##*/}" == tt-metal-home ]] || { echo "KACHELOFEN_METAL_HOME must end in /tt-metal-home" >&2; exit 2; }
mkdir -p "$H"
FARM='set -e; H=$1; M=$2; shift 2
rm -rf "$H"/* "$H"/.[!.]* 2>/dev/null || true
mkdir -p "$H/build/profiler/build_wasm/traces"
link_except() { [ -d "$1" ] || return 0
  for e in "$1"/* "$1"/.[!.]*; do [ -e "$e" ] || continue
    [ "${e##*/}" = "$3" ] || ln -s "$e" "$2/${e##*/}"; done; }
link_except "$M" "$H" build
link_except "$M/build" "$H/build" profiler
link_except "$M/build/profiler" "$H/build/profiler" build_wasm
link_except "$M/build/profiler/build_wasm" "$H/build/profiler/build_wasm" traces
exec "$@"'
# A fresh JIT cache per judge call (deleted afterwards), so a pass shows
# that this call compiled and ran the candidate. Set TT_METAL_CACHE to keep
# a cache across calls on purpose.
if [[ -n "${TT_METAL_CACHE:-}" ]]; then
  JIT=$TT_METAL_CACHE
else
  # outside KACHELOFEN_CACHE, which is bound read-only
  mkdir -p "$HOME/.cache/kachelofen-jit"
  JIT=$(mktemp -d "$HOME/.cache/kachelofen-jit/jit.XXXXXX")
fi
case "$JIT/" in
  "${KACHELOFEN_CACHE:-/nonexistent}"/*) echo "TT_METAL_CACHE must not be under KACHELOFEN_CACHE (read-only)" >&2; exit 2;;
esac
# --containall gives /tmp as apptainer's session tmpfs (64 MB by default),
# too small for the judge's copies and runner files: a fresh host folder
# per judge call, bound as TMPDIR and deleted afterwards.
TMP=${TMPDIR:-/tmp}
if [[ ${#contain[@]} -gt 0 ]]; then
  mkdir -p "$HOME/.cache/kachelofen-jit"
  TMP=$(mktemp -d "$HOME/.cache/kachelofen-jit/tmp.XXXXXX")
  binds+=(--bind "$TMP:$TMP")
fi
# tt-metal writes generated/ (watcher, inspector, fabric) below its log folder,
# by default the current folder. That can be bound read-only, and then the first
# op fails. So each call gets a fresh writable log folder, deleted afterwards.
# Set TT_METAL_LOGS_PATH to keep the logs.
if [[ -n "${TT_METAL_LOGS_PATH:-}" ]]; then
  LOGS=$TT_METAL_LOGS_PATH
  [[ "$LOGS" == /* ]] || { echo "TT_METAL_LOGS_PATH must be absolute: $LOGS" >&2; exit 2; }
  mkdir -p "$LOGS"
else
  mkdir -p "$HOME/.cache/kachelofen-jit"
  LOGS=$(mktemp -d "$HOME/.cache/kachelofen-jit/logs.XXXXXX")
fi
cleanup() {
  [[ -z "${TT_METAL_LOGS_PATH:-}" ]] && rm -rf "$LOGS"
  [[ -z "${TT_METAL_CACHE:-}" ]] && rm -rf "$JIT"
  [[ ${#contain[@]} -gt 0 ]] && rm -rf "$TMP"
  return 0
}
trap cleanup EXIT
envs=(PATH="$path" HOME="$HOME" TMPDIR="$TMP"
  TT_METAL_HOME="$H" TT_METAL_RUNTIME_ROOT="$M"
  TT_METAL_CACHE="$JIT" TT_METAL_LOGS_PATH="$LOGS"
  LD_LIBRARY_PATH="$M/build/lib"
  PYTHONPATH="$M:$M/ttnn:$M/tools:$REPO"
  PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1)
envs+=("${visible[@]}")
if [[ -n "${KACHELOFEN_VENV:-}" ]]; then
  envs+=(VIRTUAL_ENV="$KACHELOFEN_VENV")
fi
if [[ -n "${KACHELOFEN_CACHE:-}" ]]; then
  envs+=(KACHELOFEN_CACHE="$KACHELOFEN_CACHE")
fi
apptainer exec --cleanenv "${contain[@]}" "${binds[@]}" --bind "$H:$H" --bind "$JIT:$JIT" --bind "$LOGS:$LOGS" \
  "$KACHELOFEN_IMAGE" \
  bash -c "$FARM" farm "$H" "$M" env "${envs[@]}" "$py" -B -m kachelofen "$@"
