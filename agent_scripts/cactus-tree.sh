# Sourced by build.sh, test.sh and reference.sh. Sets repo to the checkout
# this script is in and CACTUSX to the Cactus tree that builds it:
#
#   - the tree CACTUSX names, when one of its arrangements is this checkout;
#   - else, when this checkout is a git worktree and one of the arrangements
#     is its main checkout, the shadow tree
#     $CACTUSX/worktrees/<main checkout>-<worktree>: the flesh and every
#     other arrangement symlinked from the tree CACTUSX names, that one
#     arrangement symlinked to this worktree, and configs/, exe/ and TEST/
#     of its own, so worktrees build and test side by side.
#
# The flesh takes its home from the directory make runs in (CCTK_HOME in
# its Makefile), so a shadow tree needs nothing but the cd the scripts
# already do. A shadow tree whose worktree is gone is deleted here.

if [ -z "${CACTUSX:-}" ]; then
  echo "✗ missing required env var: CACTUSX (a Cactus tree with this repo, or the main checkout of this worktree, symlinked in arrangements/)" >&2
  return 1
fi

_physical() { (cd "$1" 2>/dev/null && pwd -P); }

# _arrangement_of <tree> <dir>: is an arrangement of <tree> that directory?
_arrangement_of() {
  local a
  for a in "$1"/arrangements/*; do
    [ "$(_physical "$a")" = "$2" ] && return 0
  done
  return 1
}

repo="$(_physical "$(dirname "${BASH_SOURCE[0]}")/..")"
_base="$(_physical "$CACTUSX")"
if [ -z "$_base" ]; then
  echo "✗ CACTUSX is not a directory: $CACTUSX" >&2
  return 1
fi

if _arrangement_of "$_base" "$repo"; then
  return 0
fi

_main="$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
_main="$(_physical "$(dirname "${_main:-/nonexistent/.git}")")"
if [ -z "$_main" ] || ! _arrangement_of "$_base" "$_main"; then
  echo "✗ no arrangement of $_base is $repo or the main checkout of that worktree" >&2
  return 1
fi

for _d in "$_base"/worktrees/*; do
  if [ -L "$_d/worktree" ] && [ ! -e "$_d/worktree" ]; then
    echo "pruning $_d (its worktree $(readlink "$_d/worktree") is gone)"
    rm -rf "$_d"
  fi
done

_shadow="$_base/worktrees/$(basename "$_main")-$(basename "$repo")"
if [ -L "$_shadow/worktree" ] && [ "$(readlink "$_shadow/worktree")" != "$repo" ]; then
  echo "✗ $_shadow already builds another worktree: $(readlink "$_shadow/worktree")" >&2
  return 1
fi
mkdir -p "$_shadow/arrangements" || return 1
ln -sfn "$repo" "$_shadow/worktree"
for _f in Makefile lib src; do
  ln -sfn "$_base/$_f" "$_shadow/$_f"
done
for _a in "$_base"/arrangements/*; do
  if [ "$(_physical "$_a")" = "$_main" ]; then
    ln -sfn "$repo" "$_shadow/arrangements/$(basename "$_a")"
  else
    ln -sfn "$_a" "$_shadow/arrangements/$(basename "$_a")"
  fi
done

export CACTUSX="$_shadow"
