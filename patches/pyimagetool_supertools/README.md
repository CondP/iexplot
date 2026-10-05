# pyimagetool supertools merge — patch bookkeeping

Records the edits to `pyimagetool` that make `tools.new(ra)` open an enhanced
ImageTool window.

## Where these edits now live  ← read this first

**The source of truth is the git checkout**, on its own branch:

```
/Users/ajhathakur/miniconda3/PyImageTool     branch: iex-supertools  (off IEX)
```

`iex_env` has it as an **editable install** (`pip install -e .`), so
`import pyimagetool` loads *straight from that checkout* — there is no copy in
site-packages at all, exactly like iexplot:

```
pyimagetool -> /Users/ajhathakur/miniconda3/PyImageTool/pyimagetool
iexplot     -> /Users/ajhathakur/Packages/iexplot/iexplot
```

**To change pyimagetool: edit the checkout, restart the kernel. No reinstall.**

Three consequences worth remembering:

- **`git checkout IEX` (or a stash, or a pull) immediately changes what the
  running environment imports** — there is no copy insulating it. `IEX` and
  `main` are stock pyimagetool, so switching away silently removes every
  enhancement. That is the price of the editable install.
- **Do not edit site-packages** — there is nothing there to edit any more.
- Setting a **new** environment up is still `pip install -e .` (or plain
  `pip install .` for a snapshot copy) from this checkout, on this branch.

The `orig/` + `modified/` + `patches/` copies here are kept as a **backup and an
audit trail** — they are what the branch was built from, and they are how you
recover if the branch is lost or upstream moves. Everything below still applies;
just prefer the branch as the working copy.

## What the merge does

The old `supertools` window was merged into the native `tools.new(...)` window.
`tools.new` now opens the modified ImageTool, which adds three capabilities on
top of stock pyimagetool, laid out across the tab bar:

- **Bin tab** — (a) whole-cube block-average **downsample** (one integer factor
  per dimension) applied to the entire cube and reflected in every plot, plus
  (b) a **bin-extent** master toggle that shows the cursor binwidth extent on
  every plot. The native per-cursor `bin_i`/`bin_c` controls are unchanged.
- **Axes tab** — **axis order**: an inline combo listing every permutation of
  the original dims, applied live on selection (the old supertools axis swap),
  with the stock modal Transpose matrix dialog kept beside it; the two stay in
  sync, as does `ImageTool.set_transpose` called programmatically. Plus per-axis
  coordinate **offset** (additive shift of `coord_min`, non-destructive), and
  **cube rotation** (pick a plane + angle; rotate about the plane normal and
  resample the whole cube via linear interpolation, out-of-range → 0).
- **Normalize tab** — divide/subtract normalization by a reference slab
  averaged over a coordinate range on a chosen axis.
- **Info tab** — a **Save cube (.npz)** button exporting the whole processed
  cube (see below), next to the stock cursor readout.

### Transform pipeline (order matters)

```
original → downsample → normalize → rotate → offset → transpose
```

Downsample/normalize/rotate/offset controls all operate in the **original axis
order**; transpose is a pure view reorder applied **last** (it auto-permutes the
offset coords via `RegularDataArray.transpose`). `ndim` is invariant under all
five transforms, so the number of plots never changes and overlays rebuild
safely on reset.

`ImageTool.get()` returns the **live transformed view**, so the existing
per-plot `.npz` export path (`Plot_IT.tools_get` / `tools_save` → `save_ra`)
keeps working with no changes.

## Exporting the processed cube

The per-plot exporters only ever save one 2-D image or 1-D profile. To save the
**whole** processed cube — every transform applied — use:

| Where | Call |
|-------|------|
| GUI | **Info** tab → *Save cube (.npz)* (file dialog, result in the status bar) |
| Python (iexplot) | `tools_save_cube(IT_num, path)` — or `tools_save(IT_num, path, plot='cube')` |
| Python (RegularDataArray in hand) | `tools_get_cube(IT_num)` |
| pyimagetool directly | `it.get_cube()` / `it.get('cube')`, `it.export_cube(path)` |

`get_cube()` returns a **copy** in display axis order, so editing it cannot
disturb the window. `export_cube` writes `data` (N-d), `axis0 … axisN-1`,
`dims`, and — unless `include_transforms=False` — a `transforms` JSON string
from `ImageTool.transform_info()` recording the whole pipeline, so a saved cube
says how it was made:

```python
d = np.load(path)
cube = d['data']; dims = d['dims']
axes = [d['axis%d' % i] for i in range(cube.ndim)]
import json; how = json.loads(str(d['transforms']))
```

`Plot_IT.py` gained `tools_get_cube` / `tools_save_cube` and the `plot='cube'`
route in `tools_save`; the per-plot functions are otherwise untouched.

### Reopening a saved .npz

`pyimagetool.ra_from_npz(src, prefix='')` rebuilds a `RegularDataArray` from any
archive in this layout — whole-cube exports, per-plot exports, and iexplot's
`save_ra` output all share it. `src` may be a path or an already-open
`np.load` NpzFile. Both window openers take a path directly:

```python
tools.new('cube.npz')            # whole-cube export -> ImageTool
cubeslicer.new('cube.npz')       # whole-cube export -> CubeSlicer
ra = ra_from_npz('both.npz', prefix='map_')   # one array out of a which='both' file
```

Array inputs (`np.array`, `RegularDataArray`, pynData for cubeslicer) pass
through untouched, so nothing existing changes.

A **CubeSlicer `map`/`cut` export is 2-D and cannot be reopened in CubeSlicer**,
which needs a cube; it says so explicitly rather than failing later. The reader
also raises a specific message for a missing `data` key (naming the prefixes the
archive does hold), a missing or wrong-length `axis<i>`, and an axis that is not
evenly spaced — that last one matters because `RegularDataArray` assumes a
regular grid and would otherwise misrepresent the scale silently. A length-1
axis is legal and gets `delta = 1.0`.

Any `transforms` record is ignored when rebuilding; read it separately with
`json.loads(str(np.load(path)['transforms']))`.

## Input types

`tools.new(...)` / `ImageTool(...)` accept a **numpy array**, a
**`RegularDataArray`**, or an **xarray `DataArray`** — *not* a pynData object.
Convert first:

```python
from iexplot.IEX_pkg.Plot_IT import pynData_to_ra
tools.new(pynData_to_ra(d))          # d is pynData, e.g. a k-converted cube
```

`pynData_to_ra` transposes `(y, x, …)` → `(x, y, …)` and carries the scales
across; a descending axis (a BE scale, say) is flipped to ascending by
`RegularDataArray`, with the data flipped to match.

Passing pynData used to fail with an opaque `TypeError: ufunc 'isnan' not
supported ...` from the NaN pre-scan in `ImageTool.__init__`, because pynData
has no `.values` and the object itself reached `np.isnan`. That scan is now
guarded on `isinstance(d, np.ndarray) and d.dtype.kind in 'fc'`, so unsupported
input falls through to `RegularDataArray`'s clear *"Input data is not recognized
by RegularDataArray"*. NaN handling for float/complex arrays is unchanged (warn
+ zero); integer and boolean arrays skip a scan that could never find anything.

**Bug fix in the same area**: `ImageTool.get('<plot>')` used to return
slot-generic dim names — `'xz'` reported `('x','y')`, `'zy'` reported
`('y','x')` — regardless of which cube axes the slot showed, so exported
slices were mislabelled (badly so once an axis reorder was applied). The
coordinate axes were always correct; only the names were wrong. `get()` now
names them from the current cube dims and returns a copy. Nothing but the
exporter read those names (`tools_plot_inline` labels from `it.data.dims`).

## Installing into another python environment

**`pip install iexplot` does not work** — neither package is on PyPI:

```
ERROR: No matching distribution found for iexplot
ERROR: No matching distribution found for pyimagetool
```

Now that the pyimagetool edits live on the `iex-supertools` branch of the
checkout, a new env is just two installs from local paths:

```bash
cd /Users/ajhathakur/miniconda3/PyImageTool && git checkout iex-supertools
/path/to/env/bin/python -m pip install -e .      # or plain `install .` for a copy
/path/to/env/bin/python -m pip install -e /Users/ajhathakur/Packages/iexplot
```

`../install_into_env.sh /path/to/env/bin/python` does that and verifies the
result, which is worth it the first time. It installs pyimagetool from the
checkout (default
`/Users/ajhathakur/miniconda3/PyImageTool`, override with `PYIMAGETOOL_SRC=`),
installs iexplot from this working tree, checks the six enhanced files are in
place, and runs every verification suite with that env's python. When the
install is **editable** it only reports drift against `modified/` rather than
copying — overwriting the checkout would destroy whatever is being worked on
there. Flags: `--no-editable` for a copy install of iexplot rather than a
develop install, `--skip-pip` to only re-sync the files and verify. Re-running
is safe.

Two things to watch:

- **The checkout must be on `iex-supertools`.** On `IEX` or `main` it is stock,
  and `pip install .` would install a pyimagetool with none of the
  enhancements.
- **iexplot must come from the working tree, not GitHub.** The enhancements are
  **not on the remote** — several files are modified and `IEX_pkg/cubeslicer.py`
  and `IEX_pkg/supertools.py` are still untracked, so a fresh clone of
  `CondP/iexplot` would not have them at all. Commit and push first if another
  machine should install from git.

Then restart any running kernel in that env.

### A packaging gap in pyimagetool

`pip install .` silently drops ten files the checkout has, because `setup.py`'s
`package_data` does not list them: `cmaps/data/igor_cmap/*.txt`, the three
`*.ui` files, `normalizing/normalizing.py`, `Test.ipynb` and `cmaps/sources.md`.

(Moot for `iex_env`, which is an editable install and so runs the checkout
directly, all files present.) This is harmless for a copy install too: the igor colormaps are read from generated
`cmaps/data/*.npy` files, which are packaged and are present in this checkout,
so all 34 colormaps (`cold_warm`, `rainbow_light`, `BuPu`, …) survive an
install; and nothing loads the `.ui` files at runtime. It would bite on a
**fresh clone**, where the `.npy` files do not exist yet and the `.txt` sources
needed to generate them would not be installed. Worth fixing in `setup.py` if
this is ever installed somewhere from a clean clone.

- `orig/` — pristine (pre-edit) copies of the pyimagetool files.
- `modified/` — the current edited files (drop-in replacements).
- `patches/*.patch` — unified diffs (`orig` → `modified`).
- `tests/verify_it.py`, `tests/verify_it2.py`, `tests/verify_npz_load.py` —
  headless verification scripts.
- `../install_into_env.sh` — set all of this up in another python environment.

## Files edited in pyimagetool

| File | Change | Kind |
|------|--------|------|
| `ImageTool.py` | Transform helpers, merged state + signal wiring, `set_*` handlers, `_recompute` pipeline, fixed `reset()`, `set_bin_guides`/`_apply_bin_guides`, `_relabel_plots`, tab-strip height from `TabsWidget.sizeHint()`, whole-cube export (`get_cube`/`transform_info`/`export_cube`/`export_cube_dialog`, `get('cube')`), corrected per-plot `dims` in `get()`. | Feature |
| `widgets.py` | `TabsWidget` registers **Bin** + **Normalize** tabs, wraps every tab in a `QScrollArea` and sizes the strip to its content (`_make_scrollable`/`_fit_tab_height`); `AxesTab` gains `transpose_request`/`offset_request`/`rotate_request` plus the inline axis-order combo (`order_combo`/`order_changed`/`_emit_order`/`set_order`); `BinTab` has `downsample_request`/`bin_guide_request`; `NormalizeTab` has `normalize_request`; `InfoTab` gains the **Export** group box + `export_cube_request` and loses the never-emitted `transpose_request`. | Feature |
| `pgwidgets/BinningLine.py` | `_bins_enabled` master flag + `set_bins_enabled()`; `set_binwidth` now gates bin1/bin2 visibility on it as well as on `binwidth > min_binwidth`. | Feature |
| `DataMatrix.py` | `ra_from_npz()` — rebuild a `RegularDataArray` from an exported `.npz`. Plus a **bug fix**: the deep-copy branch returned early without setting `self.interpolator = None`, so `RegularDataArray(some_ra).interp(...)` raised `AttributeError`. | Feature + bug fix |
| `Tools.py` | `IT_container._from_npz()`; `tools.new()` accepts a `.npz` path as well as array data. | Feature |
| `__init__.py` | Export `ra_from_npz`. | Feature |

### Bin extents

There is **no custom overlay**. pyimagetool's `BinningLine` already owns a
dashed `bin1`/`bin2` pair, kept at `cursor ± binwidth/2` on every plot that
shows the axis and updated internally on cursor moves. The Bin tab checkbox is
a master enable on top of `BinningLine`'s own `binwidth > delta` gate, applied
via `ImageTool._apply_bin_guides()` (also re-applied from `reset()`, which
rebuilds the `BinningLine` objects). An earlier version drew a second, parallel
set of orange guide lines: they duplicated the native ones exactly and, lacking
the `binwidth > delta` gate, painted zero-width bins right on top of the
cursor. Lines are clamped to the axis bounds, so extents flatten onto the
cursor at the edges of the cube — that is native `BinningLine` behaviour.

### Tab layout

Tab contents used to be squeezed into a hard-coded 200 px strip, which crushed
rows to 8–15 px and clipped label / spin box / button text (this affected the
stock **Info** tab too, not only the added ones). Now: the Offsets, Downsample
and Normalize grids lay out **two label/field pairs per row**, each tab lives
in a `QScrollArea`, and the strip height is taken from the tallest tab's
content, clamped to 200–300 px. `verify_it2.py` asserts no control is laid out
below its `sizeHint` at 2D, 3D and 4D.

## How to reapply after a pyimagetool reinstall

Pick one:

**A. Copy the modified files (simplest):**
```bash
SITE=/Users/ajhathakur/miniconda3/envs/iex_env/lib/python3.8/site-packages/pyimagetool
BASE=/Users/ajhathakur/Packages/iexplot/patches/pyimagetool_supertools
for f in ImageTool.py widgets.py DataMatrix.py pgwidgets/BinningLine.py Tools.py __init__.py; do
  cp "$BASE/modified/$f" "$SITE/$f"
done
```
This is safe only if the reinstalled pyimagetool version matches the one these
were built against. If pyimagetool changed upstream, use option B and resolve
conflicts.

**B. Apply the unified diffs:**
```bash
SITE=/Users/ajhathakur/miniconda3/envs/iex_env/lib/python3.8/site-packages/pyimagetool
BASE=/Users/ajhathakur/Packages/iexplot/patches/pyimagetool_supertools
for f in ImageTool.py widgets.py DataMatrix.py pgwidgets/BinningLine.py Tools.py __init__.py; do
  /usr/bin/patch "$SITE/$f" < "$BASE/patches/$(echo $f | tr '/' '_').patch"
done
```
Note `orig/`, `modified/` and the loops above are zsh-safe only with the file
list written out inline — an unquoted `$FILES` variable does **not** word-split
in zsh. (Use `/usr/bin/patch` explicitly — a `patch` shim earlier on `PATH` rejects
GNU-style flags. `orig/` and `modified/` mirror the package tree, so `$f` may
contain a subdirectory; the patch filenames flatten `/` to `_`.)

## Verify (headless)

```bash
cd /Users/ajhathakur/Packages/iexplot/patches/pyimagetool_supertools/tests
QT_QPA_PLATFORM=offscreen /Users/ajhathakur/miniconda3/envs/iex_env/bin/python verify_it.py
QT_QPA_PLATFORM=offscreen /Users/ajhathakur/miniconda3/envs/iex_env/bin/python verify_it2.py
QT_QPA_PLATFORM=offscreen /Users/ajhathakur/miniconda3/envs/iex_env/bin/python verify_npz_load.py
```
Expect `ALL CHECKS PASSED`, `SUPPLEMENTAL CHECKS PASSED` and `NPZ LOAD CHECKS
PASSED`. `verify_it.py`
covers the transform pipeline and the bin-extent gating; `verify_it2.py` covers
rotation, the 2D cube, and tab-layout clipping; `verify_npz_load.py` covers
reopening a saved `.npz`. These construct
`ImageTool(ra, layout=...)` directly — do **not** call `tools.new()`/
`imagetool()` headless, as they enter `app.exec_()` and block.

## Upstream candidates

The `DataMatrix.py` interpolator init is a genuine pyimagetool bug independent
of this feature work and is worth reporting/PRing upstream. The `reset()` and
`transpose_request` cleanups in `ImageTool.py`/`widgets.py` are entangled with
the feature and would need separating first.

## Related source

- Port source (do not edit): `iexplot/IEX_pkg/supertools.py` (`_downsample_ra`,
  `_normalize_ra`, `_ra_export_dict`, `save_ra`) — ported into `ImageTool.py`.
- Export path: `iexplot/IEX_pkg/Plot_IT.py` — per-plot `tools_get`/`tools_save`
  (unchanged) plus `tools_get_cube`/`tools_save_cube` for the whole cube. This
  file is part of iexplot (an editable install), so it is **not** covered by the
  reapply recipes above; only the pyimagetool files are.
