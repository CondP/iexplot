# cubeslicer additions — bookkeeping

Additions to the CubeSlicer window (`iexplot/IEX_pkg/cubeslicer.py`):

1. a **Save .npz** export button, so a slice can be written from the window
   instead of only from Python;
2. a **colour selector** with a **gamma** slider;
3. in-plane **rotation** and **2–6 fold symmetrization** of the slice.

## 1. Export button

An *export* row in the `cube slicer` group box, under the energy slider:

| widget | attribute | purpose |
|--------|-----------|---------|
| combo (`cut` / `map` / `both`) | `_export_combo` | which view to write; defaults to `cut`, matching `save()` |
| button *Save .npz* | `_export_button` | opens a file dialog, then writes |
| status label | `_export_label` | `saved` / `failed`; the tooltip carries the path or the reason |

The handler is `CubeSlicer._export_clicked`. It only seeds a filename
(`<window name>_<which>.npz`) and reports the outcome — the writing itself is
the **existing** `CubeSlicer.save(path, which=...)`, unchanged, so the GUI and
the Python API produce byte-identical files and there is one implementation of
the file layout.

Nothing else changed: `save()`, `get_map()`, `get_cut()`, and the container
methods (`cubeslicer.save(num, path, which)`) all behave exactly as before.

## File layout

Same as `save()`. One view (`cut` or `map`):

```python
d = np.load(path)
img = d['data']; a0 = d['axis0']; a1 = d['axis1']; dims = d['dims']
```

`both` writes them into one archive with `cut_` / `map_` prefixes
(`cut_data`, `cut_axis0`, `cut_axis1`, `cut_dims`, and the `map_` set).

- **map** — the current constant-energy map. Available immediately.
- **cut** — the energy-vs-path band map. Depends on the drawn ROI; if it is
  unavailable `save()` raises and the button reports `failed` in the label and a
  message box, without writing a file.

## 2. Colour selector and gamma

A `colors` combo in the control box, listing **pyimagetool's** colormaps
(so `cold_warm`, `rainbow_light`, `BuPu` … are available, not just
pyqtgraph's), applied to the map and the cut together. `_apply_cmap` tries
pyimagetool's `CMap` first and falls back to pyqtgraph.

**Gamma** sits on the next row: a slider plus a typable read-out, kept in sync
both ways. The mapping is `gamma = 10**(slider/20)` over slider -20..20
(gamma 0.1 .. 10), and the warp resamples LUT index `i` at `(i/(N-1))**gamma` —
both copied from pyimagetool's Colors tab so the control feels the same. Gamma
is passed to `CMap.load_ct`; `_gamma_lut` reimplements the identical remap for
the pyqtgraph fallback path. It is **display-only**: `get_map()`, `get_cut()`
and the exports are untouched.

`CMap()` is built once and cached in `_CMAP`, with stdout suppressed:
constructing one regenerates the igor colormaps, printing a path per map and
**rewriting files inside the package**. Doing that on every colour change
would spam the console and — with pyimagetool installed editable — repeatedly
dirty the git checkout. (Importing `CMap` at all rewrites the 34 colorbar
`.jpg` icons; those are marked `skip-worktree` in the PyImageTool checkout so
they stop showing up as local modifications.)

## 3. Rotation and symmetrization

`_rotate_symmetrize(cube, angle_deg, fold, center)` rotates the two in-plane
axes counter-clockwise by `angle_deg`, then averages the plane with itself
rotated by `k*360/fold`. Controls live in a *rotate / symmetrize* group box:
angle, fold (off, 2…6) and the rotation centre, with a reset button.

Applied **to the cube inside `_rebuild_cube`**, not to the displayed image, so
the map, the path cut and every export stay consistent. Output is on the
**same grid**, so the extent and the drawn path survive a change of angle.

- **Centre** defaults to the coordinate origin — the physical centre for a
  k-space cube — falling back to the middle of the map when 0 is off it. It is
  re-seeded when the energy axis changes, and editable.
- **Folds that rotate in from outside the measured area are dropped from the
  average, not counted as zero**, so symmetrizing does not put a dark rim on
  the edges. Pixels with no contribution at all are NaN.
- The two in-plane axes are rotated as if they share units. True for kx/ky;
  meaningless for unlike axes, though nothing prevents it.

## Verify

```bash
cd /Users/ajhathakur/Packages/iexplot/patches/cubeslicer_export
P=/Users/ajhathakur/miniconda3/envs/iex_env/bin/python
QT_QPA_PLATFORM=offscreen $P test_cubeslicer_export.py     # CUBESLICER EXPORT OK
QT_QPA_PLATFORM=offscreen $P test_rotate_symmetrize.py     # ROTATE/SYMMETRIZE MATH OK
QT_QPA_PLATFORM=offscreen $P test_colors_rotate_gui.py     # CUBESLICER COLOURS + ROTATE/SYMMETRIZE OK
QT_QPA_PLATFORM=offscreen $P test_gamma.py                 # GAMMA OK
```

`test_rotate_symmetrize.py` checks the geometry against known-symmetric data:
an m-fold pattern is unchanged by m-fold symmetrization (m = 2…6); a single
lobe *becomes* m-fold and its peak drops by m; +90° sends a lobe at
(kx,ky)=(1,0) to (0,1); an off-centre rotation centre is honoured; the grid,
dims, delta, coord_min and axes are preserved; corners rotated in from outside
are NaN; and a flat field stays flat under symmetrization (no dark rim). It
deliberately uses smooth Gaussian lobes rather than `cos(m·θ)`, which has an
angular singularity at the origin that would measure bilinear interpolation
error instead of the code. 90°/180° come out exact; other angles carry ~1e-2
relative interpolation error, as expected.

`test_colors_rotate_gui.py` drives the widgets: the combo applies the same LUT
to both images and different names give different LUTs; the centre seeds to
the origin; rotation moves the lobe and the cut still recomputes; each fold
divides the peak by N; returning to *off* reproduces the original map exactly;
the export carries the transformed slice; reset restores the centre; and no
control is laid out below its `sizeHint`.

`test_gamma.py` checks the slider/spin-box round trip in both directions with
no echo or drift; that `10**(v/20)` holds at the ends and mid-scale; that gamma
changes the LUT on the map and the cut together; that gamma > 1 darkens the low
end and gamma < 1 brightens it; that returning to 1.0 restores the original LUT
exactly; that changing colour keeps the gamma; that `_gamma_lut` reproduces
`CMap.update_ct` exactly; and that the exported data is unaffected.

`test_cubeslicer_export.py` covers the export row: present, enabled and laid out
at no less than its `sizeHint`; `map`, `cut` and `both` archives match the live
`get_map()` / `get_cut()` data, axes and dims; `save()` refuses when the
requested view is missing and writes nothing; and the button handler itself —
with `QFileDialog.getSaveFileName` monkey-patched — writes the right file, sets
the label, treats a cancelled dialog as a no-op, and reports failures.

Note the test stubs the file dialog rather than clicking through it: calling
`click()` on the button for real opens a **modal** `QFileDialog` that blocks
even under `QT_QPA_PLATFORM=offscreen`.
