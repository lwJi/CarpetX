# Sourced by build.sh, test.sh and reference.sh. Sets repo to the checkout
# this script is in and CACTUSX to the Cactus tree that builds it, the one
# whose arrangements/CarpetX is this checkout:
#
#   - the tree CACTUSX names, when its arrangements/CarpetX is this checkout;
#   - else, when this checkout is a git worktree and that arrangement is its
#     main checkout, the shadow tree .cactus/Cactus inside this worktree:
#     the flesh and every other arrangement symlinked from the tree CACTUSX
#     names, arrangements/CarpetX symlinked to this worktree, and configs/,
#     exe/ and TEST/ of its own, so worktrees build and test side by side.
#
# The flesh takes its home from the directory make runs in (CCTK_HOME in
# its Makefile), so a shadow tree needs nothing but the cd the scripts
# already do. .cactus/ ignores itself (its .gitignore is "*"), so git
# worktree remove takes the shadow tree with the worktree.

if [ -z "${CACTUSX:-}" ]; then
  echo "✗ missing required env var: CACTUSX (a Cactus tree whose arrangements/CarpetX is this repo, or the main checkout of this worktree)" >&2
  return 1
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
_base="$(cd "$CACTUSX" 2>/dev/null && pwd -P)" || {
  echo "✗ CACTUSX is not a directory: $CACTUSX" >&2
  return 1
}

if ! [[ "$_base/arrangements/CarpetX" -ef "$repo" ]]; then
  _common="$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
  if ! [[ "$_base/arrangements/CarpetX" -ef "$(dirname "${_common:-/nonexistent/.git}")" ]]; then
    echo "✗ $_base/arrangements/CarpetX is neither $repo nor the main checkout of that worktree" >&2
    return 1
  fi
  CACTUSX="$repo/.cactus/Cactus"
  rm -rf "$CACTUSX/arrangements" &&
    mkdir -p "$CACTUSX/arrangements" &&
    echo '*' > "$repo/.cactus/.gitignore" &&
    ln -sf "$_base/Makefile" "$_base/lib" "$_base/src" "$CACTUSX/" &&
    ln -s "$repo" "$CACTUSX/arrangements/CarpetX" || return 1
  for _arr in "$_base"/arrangements/*; do
    [ "${_arr##*/}" = CarpetX ] || ln -s "$_arr" "$CACTUSX/arrangements/" || return 1
  done
fi

if ! [[ "$CACTUSX/arrangements/CarpetX" -ef "$repo" ]]; then
  echo "✗ $CACTUSX/arrangements/CarpetX is not $repo" >&2
  return 1
fi
export CACTUSX
