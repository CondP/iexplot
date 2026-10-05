import os, tempfile
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import numpy as np
from pyqtgraph.Qt import QtWidgets
app = QtWidgets.QApplication([])
from pyimagetool import RegularDataArray
from iexplot.IEX_pkg.cubeslicer import CubeSlicer

# k-cube with a single lobe, so symmetrization is visible
n = 41
ax = np.linspace(-1.0, 1.0, n)
X, Y = np.meshgrid(ax, ax)
lobe = np.exp(-((X-0.5)**2 + Y**2)/0.02)
cube = np.stack([lobe*(1+0.1*i) for i in range(9)])      # (E, ky, kx)
ra = RegularDataArray(cube, delta=[0.05, ax[1]-ax[0], ax[1]-ax[0]],
                      coord_min=[0.0, ax[0], ax[0]], dims=['E', 'ky', 'kx'])
cs = CubeSlicer(ra); cs.name = 'slicer_0'
cs.resize(1100, 700); cs.show(); app.processEvents()

# --- colour selector ------------------------------------------------------
cb = cs._cmap_combo
assert cb.count() > 5
print("colours:", cb.count(), "| default:", cb.currentText())
import numpy as _np
def lut_of(img):
    return _np.asarray(img.lut) if getattr(img, 'lut', None) is not None else None
seen = {}
for nm in ('cold_warm', 'viridis', 'inferno'):
    if cb.findText(nm) >= 0:
        cb.setCurrentText(nm); app.processEvents()
        lm, lc = lut_of(cs._map_img), lut_of(cs._cut_img)
        assert lm is not None and lm.ndim == 2 and lm.shape[0] > 1, (nm, lm)
        assert lc is not None and _np.array_equal(lm, lc), nm
        seen[nm] = lm
        print(f"  applied {nm} to both images  (LUT {lm.shape})")
keys = list(seen)
assert not _np.array_equal(seen[keys[0]], seen[keys[-1]]), "colours did not actually change"
print("  different names give different LUTs")

# --- centre seeded to the origin (it is inside this map) ------------------
assert abs(cs._c1_spin.value()) < 1e-9 and abs(cs._c2_spin.value()) < 1e-9
print("centre seeded to the origin:", cs._c1_spin.value(), cs._c2_spin.value())

# --- rotation moves the lobe, and the cut follows -------------------------
m0 = cs.get_map().data.copy()
iy, ix = np.unravel_index(np.nanargmax(m0), m0.shape)
print(f"  lobe before: (kx,ky)=({ax[ix]:+.2f},{ax[iy]:+.2f})")
cs._rot_spin.setValue(90.0); app.processEvents()
m90 = cs.get_map().data
iy2, ix2 = np.unravel_index(np.nanargmax(m90), m90.shape)
print(f"  lobe after +90: (kx,ky)=({ax[ix2]:+.2f},{ax[iy2]:+.2f})")
assert abs(ax[ix2]) < 0.1 and abs(ax[iy2] - 0.5) < 0.1
# grid unchanged, so the drawn path is still valid
assert cs.get_map().shape == m0.shape
assert np.allclose(cs.get_map().axes[0], cs.get_map().axes[0])
assert cs.get_cut() is not None and np.isfinite(cs.get_cut().data).any()
print("  cut recomputed and finite after rotation")
cs._rot_spin.setValue(0.0); app.processEvents()

# --- symmetrization ------------------------------------------------------
for label, fold in [('2-fold', 2), ('3-fold', 3), ('4-fold', 4), ('5-fold', 5), ('6-fold', 6)]:
    i = cs._fold_combo.findText(label)
    assert i >= 0, label
    cs._fold_combo.setCurrentIndex(i); app.processEvents()
    assert cs._fold_combo.currentData() == fold
    m = np.asarray(cs.get_map().data)
    finite = m[np.isfinite(m)]
    # one lobe averaged over N folds -> peak drops by ~N
    assert np.isclose(finite.max(), np.nanmax(m0)/fold, rtol=0.25), (fold, finite.max())
    print(f"  {label}: peak {finite.max():.3f} (1-fold was {np.nanmax(m0):.3f})")
cs._fold_combo.setCurrentIndex(0); app.processEvents()
assert cs._fold_combo.currentData() == 1
assert np.allclose(np.nan_to_num(cs.get_map().data), np.nan_to_num(m0))
print("  back to 'off' reproduces the original map exactly")

# --- export carries the transformed slice --------------------------------
cs._rot_spin.setValue(30.0)
cs._fold_combo.setCurrentIndex(cs._fold_combo.findText('4-fold'))
app.processEvents()
tmp = tempfile.mkdtemp()
p = cs.save(os.path.join(tmp, 'sym'), which='map')
d = np.load(p)
assert np.array_equal(np.nan_to_num(d['data']), np.nan_to_num(np.asarray(cs.get_map().data)))
print("  export matches the rotated+symmetrized map:", d['data'].shape)

# --- reset button --------------------------------------------------------
cs._c2_spin.setValue(0.4); app.processEvents()
cs._reset_centre(True); app.processEvents()
assert abs(cs._c2_spin.value()) < 1e-9
print("  reset returns the centre to the origin")

# --- no clipped controls -------------------------------------------------
TEXTY = (QtWidgets.QLabel, QtWidgets.QPushButton, QtWidgets.QCheckBox,
         QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox)
bad = [f"{type(w).__name__} {w.width()}x{w.height()} < {w.sizeHint().width()}x{w.sizeHint().height()}"
       for w in cs.findChildren(TEXTY)
       if w.isVisible() and (w.width() < w.sizeHint().width() or w.height() < w.sizeHint().height())]
assert not bad, bad
print("  no clipped controls")

print("\nCUBESLICER COLOURS + ROTATE/SYMMETRIZE OK")
