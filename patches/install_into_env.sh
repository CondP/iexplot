#!/usr/bin/env bash
# Set up the enhanced tools in ANOTHER python environment.
#
#   ./install_into_env.sh /path/to/otherenv/bin/python [--no-editable]
#
# Neither iexplot nor pyimagetool is on PyPI, and the pyimagetool enhancements
# live as direct edits to site-packages, so `pip install iexplot` does not work
# and would not be enough if it did. This does the three things that are needed:
#
#   1. install pyimagetool from the local checkout -- which must be on the
#      iex-supertools branch, where the enhancements live
#   2. install iexplot from THIS working tree (not GitHub -- see the README)
#   3. make sure the six enhanced files are in place -- copied into
#      site-packages for a normal install, or just checked for drift when the
#      install is editable (then the checkout itself is what runs)
#   4. run the headless verification suites with that env's python
#
# Re-running is safe: step 3 is a plain copy, and it is a no-op if the env is
# already up to date.
set -euo pipefail

BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"          # .../iexplot/patches
IEXPLOT_SRC="$(dirname "$BASE")"                              # .../iexplot
PATCHDIR="$BASE/pyimagetool_supertools"
PYIMAGETOOL_SRC="${PYIMAGETOOL_SRC:-/Users/ajhathakur/miniconda3/PyImageTool}"

PY=""
EDITABLE="-e"
SKIP_PIP=0
for arg in "$@"; do
  case "$arg" in
    --no-editable) EDITABLE="" ;;
    --skip-pip)    SKIP_PIP=1 ;;   # only re-copy the patched files + verify
    -h|--help)
      echo "usage: $0 /path/to/env/bin/python [--no-editable] [--skip-pip]"; exit 0 ;;
    *) PY="$arg" ;;
  esac
done
if [ -z "$PY" ]; then
  echo "usage: $0 /path/to/env/bin/python [--no-editable] [--skip-pip]" >&2
  exit 2
fi
if [ ! -x "$PY" ]; then
  echo "error: '$PY' is not an executable python" >&2
  exit 2
fi

# the files that carry the enhancements (paths relative to the package root)
FILES=(ImageTool.py widgets.py DataMatrix.py pgwidgets/BinningLine.py Tools.py __init__.py)

echo "==> target: $("$PY" -c 'import sys; print(sys.executable, sys.version.split()[0])')"

# --- 1. pyimagetool -------------------------------------------------------
if [ "$SKIP_PIP" = 1 ]; then
  echo "==> --skip-pip: leaving pyimagetool / iexplot installs alone"
elif ! "$PY" -c 'import pyimagetool' >/dev/null 2>&1; then
  if [ ! -d "$PYIMAGETOOL_SRC" ]; then
    echo "error: pyimagetool is not installed and the checkout is not at" >&2
    echo "       $PYIMAGETOOL_SRC  (set PYIMAGETOOL_SRC=... to override)" >&2
    exit 1
  fi
  echo "==> installing pyimagetool from $PYIMAGETOOL_SRC"
  BR="$(git -C "$PYIMAGETOOL_SRC" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
  if [ "$BR" != "iex-supertools" ]; then
    echo "WARNING: $PYIMAGETOOL_SRC is on branch '$BR', not 'iex-supertools'." >&2
    echo "         That branch is stock pyimagetool; step 3 will patch the install" >&2
    echo "         afterwards, but 'git checkout iex-supertools' first is cleaner." >&2
  fi
  "$PY" -m pip install "$PYIMAGETOOL_SRC"
else
  echo "==> pyimagetool already installed"
fi

VER="$("$PY" -c 'import importlib.metadata as m; print(m.version("pyimagetool"))' 2>/dev/null || echo unknown)"
if [ "$VER" != "1.1" ]; then
  echo "WARNING: the patched files were built against pyimagetool 1.1, this env has $VER." >&2
  echo "         Copying them may clobber upstream changes -- apply patches/*.patch by hand" >&2
  echo "         and resolve the conflicts instead. Continuing in 5s, Ctrl-C to stop." >&2
  sleep 5
fi

# --- 2. iexplot -----------------------------------------------------------
# From this working tree on purpose: the enhancements are not on the GitHub
# remote (see "Installing elsewhere" in the README).
if [ "$SKIP_PIP" = 0 ]; then
  echo "==> installing iexplot from $IEXPLOT_SRC ${EDITABLE:+(editable)}"
  "$PY" -m pip install $EDITABLE "$IEXPLOT_SRC"
fi

# --- 3. make sure the enhanced files are in place -------------------------
SITE="$("$PY" -c 'import os, pyimagetool; print(os.path.dirname(pyimagetool.__file__))')"
# An editable install resolves to the git checkout itself. Copying over that
# would overwrite whatever is being worked on there, so in that case only
# report -- the branch is the source of truth, not modified/.
if git -C "$SITE" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  BR="$(git -C "$SITE" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
  echo "==> editable install: $SITE (branch $BR) -- checking, not copying"
  DRIFT=0
  for f in "${FILES[@]}"; do
    if cmp -s "$PATCHDIR/modified/$f" "$SITE/$f"; then
      echo "    matches modified/     $f"
    else
      echo "    DIFFERS from modified/  $f"
      DRIFT=1
    fi
  done
  if [ "$DRIFT" = 1 ]; then
    echo "    note: that is expected if the checkout has moved on since the" >&2
    echo "          backup was taken -- or a sign it is on the wrong branch." >&2
    echo "          Refresh with: cp \"$SITE\"/<file> \"$PATCHDIR/modified\"/<file>" >&2
  fi
else
  echo "==> patching $SITE"
  for f in "${FILES[@]}"; do
    if [ ! -f "$PATCHDIR/modified/$f" ]; then
      echo "error: missing $PATCHDIR/modified/$f" >&2
      exit 1
    fi
    mkdir -p "$(dirname "$SITE/$f")"
    if cmp -s "$PATCHDIR/modified/$f" "$SITE/$f"; then
      echo "    ok (already current)  $f"
    else
      cp "$PATCHDIR/modified/$f" "$SITE/$f"
      echo "    copied                $f"
    fi
  done
fi

# --- 4. verify ------------------------------------------------------------
echo "==> verifying"
cd "$PATCHDIR/tests"
for t in verify_it.py verify_it2.py verify_npz_load.py; do
  QT_QPA_PLATFORM=offscreen "$PY" "$t" >/tmp/_iex_$t.log 2>&1 \
    && echo "    PASS  $t" \
    || { echo "    FAIL  $t  (see /tmp/_iex_$t.log)"; tail -5 "/tmp/_iex_$t.log"; exit 1; }
done
cd "$BASE/cubeslicer_export"
QT_QPA_PLATFORM=offscreen "$PY" test_cubeslicer_export.py >/tmp/_iex_cs.log 2>&1 \
  && echo "    PASS  test_cubeslicer_export.py" \
  || { echo "    FAIL  test_cubeslicer_export.py (see /tmp/_iex_cs.log)"; tail -5 /tmp/_iex_cs.log; exit 1; }
cd "$BASE/stack_EAs_speedup/tests"
for t in eq_stack_EAs.py test_BE_false.py; do
  "$PY" "$t" >/tmp/_iex_$t.log 2>&1 \
    && echo "    PASS  $t" \
    || { echo "    FAIL  $t  (see /tmp/_iex_$t.log)"; tail -5 "/tmp/_iex_$t.log"; exit 1; }
done

echo "==> done. Restart any running kernel in that env before importing."
