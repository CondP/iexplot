import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import numpy as np
from pyqtgraph.Qt import QtWidgets
app = QtWidgets.QApplication([])
from pyimagetool import RegularDataArray
from iexplot.IEX_pkg.cubeslicer import _rotate_symmetrize, _cmap_names, CubeSlicer

# symmetric grid centred on 0 so rotation about the origin is exact
n = 81
ax = np.linspace(-2.0, 2.0, n)
X, Y = np.meshgrid(ax, ax)
R = np.hypot(X, Y); TH = np.arctan2(Y, X)

def cube(plane):
    return RegularDataArray(plane[None, :, :].copy(), delta=[1.0, ax[1]-ax[0], ax[1]-ax[0]],
                            coord_min=[0.0, ax[0], ax[0]], dims=['E', 'ky', 'kx'])

def plane_of(c): return np.asarray(c.data[0], float)

# --- identity: no rotation, fold off -> the very same object -------------
c0 = cube(np.cos(3*TH) * np.exp(-R))
assert _rotate_symmetrize(c0, 0.0, 1, (0, 0)) is c0
print("no-op returns the input untouched")

# --- an m-fold pattern is invariant under m-fold symmetrization ----------
# smooth lobes, not cos(m*theta): that has an angular singularity at the
# origin where bilinear interpolation is meaningless, which would measure the
# test function rather than the code.
def lobes(m, r0=1.0, w=0.10):
    out = np.zeros_like(X)
    for k in range(m):
        a = 2*np.pi*k/m
        out += np.exp(-((X - r0*np.cos(a))**2 + (Y - r0*np.sin(a))**2) / w)
    return out

for m in (2, 3, 4, 5, 6):
    p = lobes(m)
    out = plane_of(_rotate_symmetrize(cube(p), 0.0, m, (0.0, 0.0)))
    ok = np.isfinite(out)
    err = np.abs(out[ok] - p[ok]).max() / p.max()
    print(f"  {m}-fold pattern under {m}-fold symmetrization: rel err {err:.2e}")
    assert err < 2e-2, (m, err)

# --- symmetrizing a 1-fold blob MAKES it m-fold --------------------------
blob = np.exp(-((X-1.0)**2 + Y**2) / 0.05)      # single lobe at (kx,ky)=(1,0)
for m in (2, 3, 4, 5, 6):
    out = plane_of(_rotate_symmetrize(cube(blob), 0.0, m, (0.0, 0.0)))
    # rotating the RESULT by 360/m must reproduce it
    again = plane_of(_rotate_symmetrize(cube(np.nan_to_num(out)), 360.0/m, 1, (0.0, 0.0)))
    ok = np.isfinite(out) & np.isfinite(again) & (R < 1.6)
    err = np.abs(out[ok] - again[ok]).max() / max(out[ok].max(), 1e-12)
    peaks = out.max()
    print(f"  {m}-fold of one lobe -> invariant under 360/{m} rot: rel err {err:.2e}")
    assert err < 5e-2, (m, err)
    assert np.isclose(peaks, blob.max()/m, rtol=0.2), (m, peaks, blob.max()/m)

# --- rotation direction: +90 deg CCW moves +kx onto +ky ------------------
out = plane_of(_rotate_symmetrize(cube(blob), 90.0, 1, (0.0, 0.0)))
iy, ix = np.unravel_index(np.nanargmax(out), out.shape)
print(f"  lobe at (kx,ky)=(1,0) rotated +90 -> (kx,ky)=({ax[ix]:+.2f},{ax[iy]:+.2f})")
assert abs(ax[ix] - 0.0) < 0.1 and abs(ax[iy] - 1.0) < 0.1, (ax[ix], ax[iy])

# --- off-centre rotation centre is honoured ------------------------------
out = plane_of(_rotate_symmetrize(cube(blob), 180.0, 1, (0.0, 0.5)))  # centre kx=0.5
iy, ix = np.unravel_index(np.nanargmax(out), out.shape)
print(f"  180 deg about kx=0.5 sends lobe 1.0 -> {ax[ix]:+.2f} (expect 0.0)")
assert abs(ax[ix] - 0.0) < 0.1 and abs(ax[iy]) < 0.1

# --- grid, extent and energy axis are untouched --------------------------
c = cube(blob)
r = _rotate_symmetrize(c, 33.0, 4, (0.0, 0.0))
assert r.shape == c.shape and tuple(r.dims) == tuple(c.dims)
assert np.allclose(r.delta, c.delta) and np.allclose(r.coord_min, c.coord_min)
for i in range(3):
    assert np.allclose(r.axes[i], c.axes[i])
print("grid, dims, delta, coord_min and all axes preserved")

# --- corners rotated in from outside are NaN, not zero -------------------
r = _rotate_symmetrize(cube(np.ones_like(blob)), 45.0, 1, (0.0, 0.0))
p = plane_of(r)
assert np.isnan(p[0, 0]), "outside-the-data corner should be NaN"
mid = p[n//2, n//2]
assert np.isclose(mid, 1.0, atol=1e-6), mid
print("corners rotated in from outside are NaN; interior unchanged")

# --- a fold that lands outside is dropped, not counted as zero -----------
flat = np.ones_like(blob)
p = plane_of(_rotate_symmetrize(cube(flat), 0.0, 4, (0.0, 0.0)))
ok = np.isfinite(p)
assert np.allclose(p[ok], 1.0, atol=1e-6), (p[ok].min(), p[ok].max())
print("4-fold of a flat field stays 1.0 (no dark rim from missing folds)")

print("\ncolormaps offered:", len(_cmap_names()), "e.g.", _cmap_names()[:4])
print("\nROTATE/SYMMETRIZE MATH OK")
