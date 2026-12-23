#!/bin/sh
# Install the secret-scan git hooks into the SHARED hooks directory.
# Worktree-safe: a linked worktree's own .git is a FILE pointing at the
# main repo, so the hooks dir must come from `git rev-parse
# --git-common-dir` - installing there covers every worktree at once.
# Zero dependencies (needs a python3 on PATH when a hook runs).
#   ./scripts/install_hooks.sh        # install / update
#   ./scripts/install_hooks.sh remove # uninstall
set -e
common_dir=$(git rev-parse --git-common-dir)
case "$common_dir" in
  /*) ;;
  *) common_dir="$(pwd)/$common_dir" ;;
esac
hooks_dir="$common_dir/hooks"
here=$(cd "$(dirname "$0")" && pwd)
if [ "${1:-}" = "remove" ]; then
  rm -f "$hooks_dir/pre-commit" "$hooks_dir/pre-push" "$hooks_dir/_common.sh"
  echo "removed: $hooks_dir/pre-commit, $hooks_dir/pre-push"
  exit 0
fi
mkdir -p "$hooks_dir"
# The hooks source _common.sh next to themselves, so copy it under the hooks
# dir too (git ignores files in hooks/ that are not named like a hook).
for hook in pre-commit pre-push; do
  cp "$here/hooks/$hook" "$hooks_dir/$hook"
  chmod +x "$hooks_dir/$hook"
done
cp "$here/hooks/_common.sh" "$hooks_dir/_common.sh"
echo "installed: $hooks_dir/pre-commit, $hooks_dir/pre-push (shared by all worktrees)"
echo "verify:    python3 scripts/scan_secrets.py"
