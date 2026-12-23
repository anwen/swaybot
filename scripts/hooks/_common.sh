# Shared by pre-commit and pre-push (sourced; keep POSIX sh).
#
# Locates the scanner: the checkout's own copy, or - for a worktree whose
# branch predates scripts/ - the one in the main checkout. If it cannot be
# found the hook fails closed: a missing scanner must never mean "no scan".
secret_scanner() {
  root=$(git rev-parse --show-toplevel) || return 1
  if [ -f "$root/scripts/scan_secrets.py" ]; then
    echo "$root/scripts/scan_secrets.py"
    return 0
  fi
  common=$(cd "$(git rev-parse --git-common-dir)" && pwd) || return 1
  for candidate in "$common/../scripts/scan_secrets.py" \
                   "$(git worktree list --porcelain | head -1 | sed 's/^worktree //')/scripts/scan_secrets.py"; do
    if [ -f "$candidate" ]; then
      echo "$candidate"
      return 0
    fi
  done
  echo "secret scanner (scripts/scan_secrets.py) not found; refusing to skip the scan" >&2
  return 1
}

secret_python() {
  for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1; then
      echo "$py"
      return 0
    fi
  done
  echo "no python interpreter on PATH; the secret scan cannot run" >&2
  return 1
}
