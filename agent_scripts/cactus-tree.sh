# Sourced by build.sh, test.sh and reference.sh. Sets repo to the checkout
# this script is in and CACTUSX to the Cactus tree that builds it, the one
# whose arrangements/CarpetX is this checkout:
#
#   - the tree CACTUSX names, when its arrangements/CarpetX is this checkout;
#   - else, when this checkout is a git worktree and that arrangement is its
#     main checkout, the shadow tree .cactus/<platform>/Cactus inside this
#     worktree: the flesh and every other arrangement symlinked from the tree
#     CACTUSX names, arrangements/CarpetX symlinked to this worktree, and
#     configs/, exe/ and TEST/ of its own, so worktrees build and test side
#     by side. <platform> keeps the host's build apart from the one a sandbox
#     makes in the same worktree.
#
# A link that is already right is left alone, so a script started while
# another one builds or tests in the same shadow tree does not disturb it.
#
# A configuration holds absolute paths to the worktree and to the tree
# CACTUSX names; the file built-for records both, and a shadow tree
# configured for others (git worktree move, another CACTUSX) is refused.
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

# _link <target> <path>: make <path> a symlink to <target>. Another script
# may be making the same link, so a failed ln is an error only when the link
# is not there afterwards.
_link() {
  [ "$(readlink "$2")" = "$1" ] && return 0
  if [ -d "$2" ] && ! [ -L "$2" ]; then
    rm -rf "$2" || return 1
  fi
  ln -sfn "$1" "$2" || [ "$(readlink "$2")" = "$1" ]
}

if ! [[ "$_base/arrangements/CarpetX" -ef "$repo" ]]; then
  _common="$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"
  if ! [[ "$_base/arrangements/CarpetX" -ef "$(dirname "${_common:-/nonexistent/.git}")" ]]; then
    echo "✗ $_base/arrangements/CarpetX is neither $repo nor the main checkout of that worktree" >&2
    return 1
  fi
  _shadow="$repo/.cactus/$(uname -s)-$(uname -m)"
  CACTUSX="$_shadow/Cactus"
  _built_for="worktree $repo
CACTUSX $_base"
  if [ "$(cat "$_shadow/built-for" 2>/dev/null)" != "$_built_for" ]; then
    if [ -d "$CACTUSX/configs" ]; then
      echo "✗ $CACTUSX was configured for another location:" >&2
      { cat "$_shadow/built-for" 2>/dev/null || echo "(not recorded)"; } | sed 's/^/    /' >&2
      echo "  and is now used for:" >&2
      printf '%s\n' "$_built_for" | sed 's/^/    /' >&2
      echo "  Its configuration holds those paths; to build from scratch: rm -rf '$_shadow'" >&2
      return 1
    fi
    mkdir -p "$_shadow" && printf '%s\n' "$_built_for" > "$_shadow/built-for" || return 1
  fi
  mkdir -p "$CACTUSX/arrangements" &&
    echo '*' > "$repo/.cactus/.gitignore" &&
    _link "$repo" "$CACTUSX/arrangements/CarpetX" || return 1
  for _name in Makefile lib src; do
    _link "$_base/$_name" "$CACTUSX/$_name" || return 1
  done
  for _arr in "$_base"/arrangements/*; do
    [ "${_arr##*/}" = CarpetX ] || _link "$_arr" "$CACTUSX/arrangements/${_arr##*/}" || return 1
  done
  for _arr in "$CACTUSX"/arrangements/*; do
    _name="${_arr##*/}"
    if ! [ -e "$_base/arrangements/$_name" ] && ! [ -L "$_base/arrangements/$_name" ]; then
      rm -rf "$_arr" || return 1
    fi
  done
fi

if ! [[ "$CACTUSX/arrangements/CarpetX" -ef "$repo" ]]; then
  echo "✗ $CACTUSX/arrangements/CarpetX is not $repo" >&2
  return 1
fi
export CACTUSX
