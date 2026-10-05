import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import numpy as np
from pyqtgraph.Qt import QtWidgets
app = QtWidgets.QApplication([])
from pyimagetool import RegularDataArray
from iexplot.IEX_pkg.cubeslicer import CubeSlicer, _gamma_lut

n = 25
ax = np.linspace(-1.0, 1.0, n)
X, Y = np.meshgrid(ax, ax)
cube = np.stack([np.exp(-((X-0.4)**2 + Y**2)/0.05)*(1+0.1*i) for i in range(7)])
ra = RegularDataArray(cube, delta=[0.05, ax[1]-ax[0], ax[1]-ax[0]],
                      coord_min=[0.0, ax[0], ax[0]], dims=['E', 'ky', 'kx'])
cs = CubeSlicer(ra); cs.resize(1100, 720); cs.show(); app.processEvents()

def lut(img): return np.asarray(img.lut) if getattr(img, 'lut', None) is not None else None

# --- defaults --------------------------------------------------------------
assert cs._gamma_slider.value() == 0
assert abs(cs._gamma_spin.value() - 1.0) < 1e-9
base = lut(cs._map_img).copy()
print("default gamma:", cs._gamma_spin.value(), "| LUT", base.shape)

# --- slider drives the spin box, gamma = 10**(v/20) ------------------------
for v, want in [(20, 10.0), (-20, 0.1), (6, 10**0.3), (0, 1.0)]:
    cs._gamma_slider.setValue(v); app.processEvents()
    got = cs._gamma_spin.value()
    assert abs(got - want) < max(0.01, 0.01*want), (v, got, want)
    print(f"  slider {v:+3d} -> gamma {got:.3f} (expect {want:.3f})")

# --- spin box drives the slider, no echo / no drift ------------------------
for g, want in [(10.0, 20), (0.1, -20), (2.0, 6), (1.0, 0)]:
    cs._gamma_spin.setValue(g); app.processEvents()
    assert cs._gamma_slider.value() == want, (g, cs._gamma_slider.value(), want)
    assert abs(cs._gamma_spin.value() - g) < 1e-9, "spin box was echoed back and moved"
    print(f"  gamma {g:5.2f} -> slider {cs._gamma_slider.value():+3d}")

# --- gamma actually changes the LUT, on BOTH images ------------------------
cs._gamma_spin.setValue(1.0); app.processEvents()
lin_map, lin_cut = lut(cs._map_img).copy(), lut(cs._cut_img).copy()
assert np.array_equal(lin_map, lin_cut)
cs._gamma_spin.setValue(3.0); app.processEvents()
hi_map, hi_cut = lut(cs._map_img).copy(), lut(cs._cut_img).copy()
assert not np.array_equal(lin_map, hi_map), "gamma did not change the LUT"
assert np.array_equal(hi_map, hi_cut), "cut image did not follow"
print("  gamma changes both LUTs together")

# --- gamma>1 darkens the low end, gamma<1 brightens it ---------------------
def mean_low(l): return float(np.asarray(l)[: len(l)//4].mean())
cs._gamma_spin.setValue(0.3); app.processEvents(); lo_g = mean_low(lut(cs._map_img))
cs._gamma_spin.setValue(1.0); app.processEvents(); mid_g = mean_low(lut(cs._map_img))
cs._gamma_spin.setValue(3.0); app.processEvents(); hi_g = mean_low(lut(cs._map_img))
print(f"  low-end mean: gamma0.3={lo_g:.1f}  gamma1={mid_g:.1f}  gamma3={hi_g:.1f}")
assert lo_g > mid_g > hi_g, (lo_g, mid_g, hi_g)

# --- back to 1.0 restores the original LUT exactly -------------------------
cs._gamma_spin.setValue(1.0); app.processEvents()
assert np.array_equal(lut(cs._map_img), base), "gamma=1 did not restore the LUT"
print("  gamma=1 restores the original LUT exactly")

# --- colour + gamma compose -----------------------------------------------
cs._cmap_combo.setCurrentText('viridis'); app.processEvents()
v1 = lut(cs._map_img).copy()
cs._gamma_spin.setValue(2.5); app.processEvents()
v2 = lut(cs._map_img).copy()
assert not np.array_equal(v1, v2)
cs._cmap_combo.setCurrentText('inferno'); app.processEvents()
i2 = lut(cs._map_img).copy()
assert not np.array_equal(v2, i2), "colour change lost the gamma or the map"
assert abs(cs._gamma_spin.value() - 2.5) < 1e-9, "gamma reset by a colour change"
print("  colour change keeps gamma at", cs._gamma_spin.value())

# --- the helper matches pyimagetool's formula ------------------------------
l = np.arange(256*3).reshape(256, 3).astype(np.uint8)
for g in (0.5, 1.0, 2.0):
    ref = l if g == 1.0 else l[np.clip(np.round((np.arange(256)/255.0)**g*255).astype(int), 0, 255)]
    assert np.array_equal(_gamma_lut(l, g), ref), g
print("  _gamma_lut matches CMap.update_ct's index remap")

# --- gamma is display-only: the exported data is untouched -----------------
d0 = np.asarray(cs.get_map().data).copy()
cs._gamma_spin.setValue(0.2); app.processEvents()
assert np.array_equal(np.nan_to_num(np.asarray(cs.get_map().data)), np.nan_to_num(d0))
print("  gamma does not touch the underlying data")

# --- nothing clipped -------------------------------------------------------
TEXTY = (QtWidgets.QLabel, QtWidgets.QPushButton, QtWidgets.QCheckBox,
         QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox, QtWidgets.QSlider)
bad = [f"{type(w).__name__} {w.width()}x{w.height()} < {w.sizeHint().width()}x{w.sizeHint().height()}"
       for w in cs.findChildren(TEXTY)
       if w.isVisible() and (w.width() < w.sizeHint().width() or w.height() < w.sizeHint().height())]
assert not bad, bad
print("  no clipped controls")

print("\nGAMMA OK")
