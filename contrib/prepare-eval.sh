#!/usr/bin/env bash
# Export one bundled task and its skill separately from the judge's bind.
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo 'usage: bash contrib/prepare-eval.sh TASK_NAME NEW_DIRECTORY' >&2
  exit 2
fi
root=$(cd "$(dirname "$0")/.." && pwd -P)
task=tasks/$1
skill=skill/tt-kernel-builder
if [[ ! -e "$root/.git" ]]; then
  # A release archive has no commit metadata. Use only bundled source paths.
  dest=$(realpath -m -- "$2")
  cd "$root"
  [[ -f "$task/task.json" ]] || { echo "Unknown task: $1" >&2; exit 1; }
  judge=(LICENSE kachelofen/*.py contrib/apptainer-judge.sh
         "$skill"/{LICENSE.txt,scripts/*.py})
  agent=("$task"/{task.json,task.md,reference.py,baseline.py}
         "$task"/candidate/{kernel.py,tests/test_*.py}
         "$skill"/{LICENSE.txt,SKILL.md,assets/*.py,references/*.md}
         "$skill"/{references/arch/*.md,scripts/*.py} contrib/bwrap-agent.sh)
  if [[ -f "$task/candidate/emulate.py" ]]; then
    agent+=("$task/candidate/emulate.py")
  fi
  for file in "${judge[@]}" "${agent[@]}"; do
    [[ -f "$file" && $(realpath -- "$file") == "$root/$file" ]] ||
      { echo "Missing or linked source: $file" >&2; exit 1; }
  done
  mkdir -- "$dest"
  mkdir -- "$dest/judge"
  cp --parents -- "${judge[@]}" "$dest/judge"
  cp --parents -- "${agent[@]}" "$dest"
  cd "$dest"
  find . -type f ! -name SOURCE.sha256 -print0 | LC_ALL=C sort -z |
    xargs -0 sha256sum > SOURCE.sha256
  echo "Prepared $task from source in $dest (see SOURCE.sha256)"
  exit 0
fi
rev=$(git -C "$root" rev-parse --verify HEAD)
git -C "$root" cat-file -e "$rev:$task/task.json"
mkdir -- "$2"
mkdir -- "$2/judge"
git -C "$root" archive "$rev" LICENSE kachelofen contrib/apptainer-judge.sh \
  "$skill"/{LICENSE.txt,scripts} | tar -xf - -C "$2/judge"
git -C "$root" archive "$rev" "$task"/{task.json,task.md,reference.py,baseline.py,candidate} \
  "$skill"/{LICENSE.txt,SKILL.md,assets,references,scripts} \
  contrib/bwrap-agent.sh | tar -xf - -C "$2"
# Only a complete export has a COMMIT marker.
printf '%s\n' "$rev" > "$2/COMMIT"
printf 'Prepared %s at %s in %s\n' "$task" "$rev" "$2"
