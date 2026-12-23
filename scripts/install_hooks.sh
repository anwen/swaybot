#!/bin/sh
# Install the secret-scan git hooks into the SHARED hooks directory.
# Worktree-safe: a linked worktree's own .git is a FILE pointing at the
# main repo, so the hooks dir must come from `git rev-parse
# --git-common-dir` — installing there covers every worktree at once.
# Zero dependencies. Run once from any checkout of this repository:
#   ./scripts/install_hooks.sh
set -e
common_dir=$(git rev-parse --git-common-dir)
case "$common_dir" in
  /*) ;;
  *) common_dir="$(pwd)/$common_dir" ;;
esac
hooks_dir="$common_dir/hooks"
mkdir -p "$hooks_dir"
here=$(cd "$(dirname "$0")" && pwd)
for hook in pre-commit pre-push; do
  cp "$here/hooks/$hook" "$hooks_dir/$hook"
  chmod +x "$hooks_dir/$hook"
done
echo "installed: $hooks_dir/pre-commit, $hooks_dir/pre-push"
echo "verify:    python3 scripts/scan_secrets.py"
