#!/usr/bin/env bash
# Runs an agent command in bubblewrap, for `kachelofen loop --agent-cmd`:
#   --agent-cmd "bash contrib/bwrap-agent.sh claude -p ..."
# The agent sees the system (/usr, /etc read-only), its work folder (the
# current folder, read-write), the run's frozen/ and rounds/ (read-only),
# the skill (read-only, as its only user skill) and the Claude login file.
# Nothing else of $HOME: no repositories, no old transcripts, no user
# settings, hooks or other skills. The network stays (the agent needs its
# API). Linux with user namespaces; on Ubuntu 23.10+ see apparmor/.
#
# Environment:
#   KACHELOFEN_SKILL        skill folder to expose (e.g. skill/tt-kernel-builder)
#   KACHELOFEN_AGENT_BIN    agent executable (default: claude, from PATH)
#   KACHELOFEN_CREDENTIALS  login file (default: ~/.claude/.credentials.json)
set -euo pipefail
W=$(pwd -P)
BIN=$(readlink -f "$(command -v "${KACHELOFEN_AGENT_BIN:-claude}")")
CREDS=${KACHELOFEN_CREDENTIALS:-$HOME/.claude/.credentials.json}
A=/home/agent
CFG=$A/.claude
test -f "$CREDS" || { echo "bwrap-agent: no login file $CREDS" >&2; exit 2; }
args=(--die-with-parent --new-session --unshare-all --share-net
  --ro-bind /usr /usr --ro-bind /etc /etc
  --symlink usr/bin /bin --symlink usr/lib /lib
  --symlink usr/lib64 /lib64 --symlink usr/sbin /sbin
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs /home --tmpfs /run
  --dir "$A/bin" --ro-bind "$BIN" "$A/bin/$(basename "${KACHELOFEN_AGENT_BIN:-claude}")"
  --symlink /usr/bin/python3 "$A/bin/python"
  --dir "$CFG" --bind "$CREDS" "$CFG/.credentials.json"
  --bind "$W" "$W")
# /etc/resolv.conf often links into /run (systemd-resolved), which the
# sandbox replaces with an empty tmpfs: bind its real folder, or DNS fails.
RC=$(readlink -f /etc/resolv.conf || true)
case "$RC" in
  /run/*) args+=(--ro-bind "$(dirname "$RC")" "$(dirname "$RC")") ;;
esac
for d in frozen rounds; do
  if [ -d "$W/../$d" ]; then
    F=$(cd "$W/../$d" && pwd -P)
    args+=(--ro-bind "$F" "$F")
  fi
done
if [ -n "${KACHELOFEN_SKILL:-}" ]; then
  skill_dest=$CFG/skills/$(basename "$KACHELOFEN_SKILL")
  args+=(--ro-bind "$KACHELOFEN_SKILL" "$skill_dest")
  if [ -d "$KACHELOFEN_SKILL/evals" ]; then
    args+=(--tmpfs "$skill_dest/evals")
  fi
fi
args+=(--chdir "$W" --clearenv --setenv HOME "$A"
  --setenv PATH "$A/bin:/usr/bin:/bin" --setenv CLAUDE_CONFIG_DIR "$CFG"
  --setenv DISABLE_AUTOUPDATER 1 --setenv LANG C.UTF-8)
exec bwrap "${args[@]}" "$@"
