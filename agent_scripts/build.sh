#!/bin/bash

. "$(dirname "${BASH_SOURCE[0]}")/cactus-tree.sh" || exit 1

# Accept either the host interface (ETKGUIDE) or the sandbox interface
# (ETKCFG + ETKTHORNLIST); explicit ETKCFG/ETKTHORNLIST take precedence.
cfg="${ETKCFG:-${ETKGUIDE:+$ETKGUIDE/macos.cfg}}"
thornlist="${ETKTHORNLIST:-${ETKGUIDE:+$ETKGUIDE/../ThornList/carpetx.th}}"
if [ -z "$cfg" ] || [ -z "$thornlist" ]; then
  echo "✗ missing required env vars: set ETKGUIDE or ETKCFG+ETKTHORNLIST" >&2
  exit 1
fi

# --fresh deletes the configuration, so it is only for a tree that has none.
# One that is there but incomplete, by the flesh Makefile's own test, is
# what a failed configure or reconfigure leaves: its objects, options and
# config.log are the user's to delete.
config="$CACTUSX/configs/carpetx"
if [ -d "$config" ] && [ ! -f "$config/config-data/cctk_Config.h" ]; then
  echo "✗ incomplete configuration: $config (a configure failed or was interrupted; see config-data/ there)" >&2
  echo "  To configure and build from scratch: rm -rf '$config'" >&2
  exit 1
fi

compile() (
  cd "$CACTUSX" || exit 1
  if [ -d configs/carpetx ]; then
    Compile-ETK -e carpetx -j8 -c "$cfg" -t "$thornlist"
  else
    # The "yes" answers the flesh's "Setup configuration carpetx (yes)?",
    # which takes an unreadable stdin as a no.
    Compile-ETK --fresh -e carpetx -j8 -c "$cfg" -t "$thornlist" <<< yes
  fi
)

log="$CACTUSX/last-build.log"
if compile > "$log" 2>&1; then
  echo "✓ build $CACTUSX/exe/cactus_carpetx"
  python3 "$repo/scripts/lint" symbols "$config/build/CarpetX"
else
  echo "--- first error lines ---"
  grep -n -m 12 -E 'error:|Error|\*\*\*' "$log" || echo "(no obvious error lines)"
  echo "--- last 40 lines ---"
  tail -40 "$log"
  echo "✗ build failed — full log: $log, build dir: $config" >&2
  exit 1
fi
