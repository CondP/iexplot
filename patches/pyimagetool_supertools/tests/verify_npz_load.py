"""
Verifies loading a .npz back in: ra_from_npz, tools.new(path), and
cubeslicer.new(path). See ../README.md ("Reopening a saved .npz").
"""
import os, json, tempfile
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import numpy as np
from pyqtgraph.Qt import QtWidgets
app = QtWidgets.QApplication([])
from pyimagetool import RegularDataArray, ra_from_npz, tools
from pyimagetool.ImageTool import ImageTool
from iexplot.IEX_pkg.cubeslicer import cubeslicer, CubeSlicer

tmp = tempfile.mkdtemp()
src = RegularDataArray(np.random.RandomState(0).rand(20, 16, 10),
                       delta=[.05, .04, .1], coord_min=[-.5, -.3, -.4],
                       dims=['kx', 'ky', 'E'])

# a *processed* cube, so we know transforms are baked into the file
it0 = ImageTool(src, layout=ImageTool.LayoutComplete)
it0.set_downsample([2, 1, 1])
it0.set_offset([0.1, 0, 0])
cube_path = it0.export_cube(os.path.join(tmp, 'cube'))

# --- ra_from_npz round-trips the cube exactly -----------------------------
ra = ra_from_npz(cube_path)
assert ra.shape == it0.data.shape, (ra.shape, it0.data.shape)
assert np.allclose(ra.data, it0.data.data)
assert tuple(ra.dims) == tuple(it0.data.dims)
for i in range(ra.ndim):
    assert np.allclose(ra.axes[i], it0.data.axes[i]), i
assert np.allclose(ra.delta, it0.data.delta) and np.allclose(ra.coord_min, it0.data.coord_min)
print("ra_from_npz:", ra.shape, tuple(ra.dims), "delta", list(np.round(ra.delta, 4)))

# an already-open NpzFile works too
assert np.allclose(ra_from_npz(np.load(cube_path)).data, ra.data)
print("accepts an open NpzFile")

# --- cubeslicer accepts the path ------------------------------------------
got = cubeslicer._to_ra(cube_path)
assert np.allclose(got.data, ra.data) and tuple(got.dims) == tuple(ra.dims)
cs = CubeSlicer(got); cs.resize(1100, 620); cs.show(); app.processEvents()
assert cs.get_map() is not None
print("cubeslicer._to_ra(path) ->", got.shape, "| CubeSlicer opens on it")

# still accepts what it always did
assert cubeslicer._to_ra(src) is src
from iexplot.pynData.pynData import nData
nd = nData(np.random.rand(8, 6, 4).astype(np.float32))
nd.updateAx('x', np.linspace(0, 1, 6), 'kx')
nd.updateAx('y', np.linspace(0, 1, 8), 'ky')
nd.updateAx('z', np.linspace(0, 1, 4), 'E')
assert cubeslicer._to_ra(nd).shape == (6, 8, 4)
print("RegularDataArray and pynData inputs unchanged")

# --- a 2D map/cut export is refused, with a message that says why ---------
cs2 = CubeSlicer(src); cs2.name = 'slicer_0'
map_path = cs2.save(os.path.join(tmp, 'map'), which='map')
try:
    cubeslicer._to_ra(map_path)
    raise AssertionError('expected a ValueError for a 2D archive')
except ValueError as e:
    assert '3D cube' in str(e) and '2D' in str(e), str(e)
    print("2D map export ->", str(e)[:78], "...")

# --- which='both' needs a prefix ------------------------------------------
both_path = cs2.save(os.path.join(tmp, 'both'), which='both')
try:
    ra_from_npz(both_path)
    raise AssertionError('expected a ValueError naming the prefixes')
except ValueError as e:
    assert "prefix='cut_'" in str(e) and "prefix='map_'" in str(e), str(e)
    print("both export ->", str(e)[:96], "...")
m = ra_from_npz(both_path, prefix='map_')
c = ra_from_npz(both_path, prefix='cut_')
assert np.allclose(m.data, cs2.get_map().data) and np.allclose(c.data, cs2.get_cut().data)
print("prefixed reads:", m.shape, tuple(m.dims), "|", c.shape, tuple(c.dims))

# --- tools.new accepts a path (register without opening a window) ---------
d = tools._from_npz(cube_path)
assert isinstance(d, RegularDataArray) and np.allclose(d.data, ra.data)
assert tools._from_npz(src) is src                      # passthrough
arr = np.random.rand(4, 3)
assert tools._from_npz(arr) is arr
print("tools.new: path -> RegularDataArray; arrays pass through untouched")

# --- bad archives fail with specific messages -----------------------------
p = os.path.join(tmp, 'nodata.npz'); np.savez(p, foo=np.arange(3))
try:
    ra_from_npz(p); raise AssertionError('expected ValueError')
except ValueError as e:
    assert "no 'data'" in str(e); print("missing data ->", str(e)[:60], "...")

p = os.path.join(tmp, 'noaxis.npz'); np.savez(p, data=np.zeros((4, 3)), axis0=np.arange(4))
try:
    ra_from_npz(p); raise AssertionError('expected ValueError')
except ValueError as e:
    assert 'axis1' in str(e); print("missing axis ->", str(e)[:66], "...")

p = os.path.join(tmp, 'badlen.npz'); np.savez(p, data=np.zeros((4, 3)),
                                              axis0=np.arange(9), axis1=np.arange(3))
try:
    ra_from_npz(p); raise AssertionError('expected ValueError')
except ValueError as e:
    assert '9 points' in str(e); print("axis length ->", str(e)[:66], "...")

p = os.path.join(tmp, 'uneven.npz')
np.savez(p, data=np.zeros((4, 3)), axis0=np.array([0., 1., 3., 7.]), axis1=np.arange(3))
try:
    ra_from_npz(p); raise AssertionError('expected ValueError')
except ValueError as e:
    assert 'not evenly spaced' in str(e); print("uneven axis ->", str(e)[:62], "...")

# --- degenerate but legal: a length-1 axis --------------------------------
p = os.path.join(tmp, 'one.npz')
np.savez(p, data=np.zeros((1, 3)), axis0=np.array([2.5]), axis1=np.arange(3.),
         dims=np.array(['a', 'b']))
r1 = ra_from_npz(p)
assert r1.shape == (1, 3) and r1.delta[0] == 1.0 and r1.coord_min[0] == 2.5
print("length-1 axis -> delta 1.0, coord_min kept")

# --- the transforms record is still readable alongside --------------------
how = json.loads(str(np.load(cube_path)['transforms']))
assert how['downsample'] == [2, 1, 1] and how['offset'] == [0.1, 0.0, 0.0]
print("transforms record intact:", how['downsample'], how['offset'])

print("\nNPZ LOAD CHECKS PASSED")
