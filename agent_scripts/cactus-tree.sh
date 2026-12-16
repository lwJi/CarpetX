# Sourced by build.sh, test.sh and reference.sh. Sets repo to the checkout
# this script is in and CACTUSX to the Cactus tree that builds it, the one
# whose arrangements/CarpetX is this checkout:
#
#   - the tree CACTUSX names, when its arrangements/CarpetX is this checkout;
#   - else, when this checkout is a git worktree and that arrangement is its
#     main checkout, the shadow tree $CACTUSX/worktrees/CarpetX/<id>/Cactus,
#     <id> being the name git keeps this worktree under (.git/worktrees/<id>),
#     which is unique in this repo only, hence the CarpetX/ above it:
#     the flesh and every other arrangement symlinked from the tree CACTUSX
#     names, arrangements/CarpetX symlinked to this worktree, and configs/,
#     exe/ and TEST/ of its own, so worktrees build and test side by side.
#
# The flesh takes its home from the directory make runs in (CCTK_HOME in
# its Makefile), so a shadow tree needs nothing but the cd the scripts
# already do. A shadow tree whose worktree is gone is deleted here,
# whichever checkout the script runs from.

if [ -z "${CACTUSX:-}" ]; then
  echo "✗ missing required env var: CACTUSX (a Cactus tree whose arrangements/CarpetX is this repo, or the main checkout of this worktree)" >&2
  return 1
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
_base="$(cd "$CACTUSX" 2>/dev/null && pwd -P)" || {
  echo "✗ CACTUSX is not a directory: $CACTUSX" >&2
  return 1
}

for _d in "$_base"/worktrees/CarpetX/*; do
  if [ -L "$_d/worktree" ] && [ ! -e "$_d/worktree" ]; then
    echo "pruning $_d (its worktree $(readlink "$_d/worktree") is gone)"
    rm -rf "$_d"
  fi
done

if ! [[ "$_base/arrangements/CarpetX" -ef "$repo" ]]; then
  { read -r _gitdir; read -r _common; } < <(git -C "$repo" rev-parse --path-format=absolute --git-dir --git-common-dir 2>/dev/null)
  if ! [[ "$_base/arrangements/CarpetX" -ef "$(dirname "${_common:-/nonexistent/.git}")" ]]; then
    echo "✗ $_base/arrangements/CarpetX is neither $repo nor the main checkout of that worktree" >&2
    return 1
  fi
  _shadow="$_base/worktrees/CarpetX/$(basename "$_gitdir")"
  rm -rf "$_shadow/Cactus/arrangements" &&
    mkdir -p "$_shadow/Cactus/arrangements" &&
    ln -sfn "$repo" "$_shadow/worktree" &&
    ln -sf "$_base/Makefile" "$_base/lib" "$_base/src" "$_shadow/Cactus/" &&
    ln -s "$_base"/arrangements/* "$_shadow/Cactus/arrangements/" &&
    ln -sfn "$repo" "$_shadow/Cactus/arrangements/CarpetX" || return 1
  CACTUSX="$_shadow/Cactus"
fi

if ! [[ "$CACTUSX/arrangements/CarpetX" -ef "$repo" ]]; then
  echo "✗ $CACTUSX/arrangements/CarpetX is not $repo" >&2
  return 1
fi
export CACTUSX
