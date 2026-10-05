import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import numpy as np
from pyqtgraph.Qt import QtWidgets
app = QtWidgets.QApplication([])

from pyimagetool import RegularDataArray
from pyimagetool.ImageTool import ImageTool

# Build a distinctive 3D cube: shape (nx,ny,nz)=(10,8,6)
nx, ny, nz = 10, 8, 6
data = np.arange(nx*ny*nz, dtype=float).reshape(nx, ny, nz)
ra = RegularDataArray(data, delta=[0.1, 0.5, 2.0], coord_min=[0.0, -2.0, 5.0],
                      dims=['x', 'y', 'z'])
it = ImageTool(ra, layout=ImageTool.LayoutComplete)

def rpt(tag):
    d = it.data
    print(f"{tag}: shape={d.shape} dims={tuple(d.dims)} "
          f"cmin={[round(c,3) for c in d.coord_min]} "
          f"delta={[round(x,3) for x in d.delta]}")

rpt("orig")
assert it.data.shape == (10, 8, 6)

# 1) Downsample factor [2,1,1] on x
it.set_downsample([2, 1, 1])
rpt("downsample[2,1,1]")
assert it.data.shape == (5, 8, 6), it.data.shape
assert abs(it.data.delta[0] - 0.2) < 1e-6
assert abs(it.data.coord_min[0] - (0.0 + 0.1*0.5)) < 1e-6  # 0.05
it.set_downsample([1, 1, 1])  # clear
rpt("downsample cleared")
assert it.data.shape == (10, 8, 6)

# 2) Normalize divide over z in [5,7]
it.set_normalize((2, 5.0, 7.0, 'divide', 0.0))
rpt("normalize divide z[5,7]")
assert it.data.shape == (10, 8, 6)
it.set_normalize(None)
rpt("normalize cleared")

# 3) Rotate xy by 90 deg -> shape invariant, resampled
it.set_rotate(('xy', 90.0))
rpt("rotate xy 90")
assert it.data.shape == (10, 8, 6)
it.set_rotate(None)
rpt("rotate cleared")

# 4) Offset per-axis
it.set_offset([1.0, 0.0, -5.0])
rpt("offset [1,0,-5]")
assert abs(it.data.coord_min[0] - 1.0) < 1e-6
assert abs(it.data.coord_min[2] - 0.0) < 1e-6
it.set_offset([0.0, 0.0, 0.0])
rpt("offset cleared")

# 5) Transpose view (reverse)
it.set_transpose([2, 1, 0])
rpt("transpose [2,1,0]")
assert tuple(it.data.dims) == ('z', 'y', 'x'), it.data.dims
assert it.data.shape == (6, 8, 10)
it.set_transpose(None)
rpt("transpose cleared")
assert tuple(it.data.dims) == ('x', 'y', 'z')

# 6) Combined pipeline: downsample x2 on x, offset x, transpose
it.set_downsample([2, 1, 1])
it.set_offset([1.0, 0.0, 0.0])
it.set_transpose([2, 1, 0])
rpt("combined ds+offset+transpose")
assert it.data.shape == (6, 8, 5), it.data.shape
assert tuple(it.data.dims) == ('z', 'y', 'x')
# offset applied in original order (x), then transposed to last position
assert abs(it.data.coord_min[2] - (0.05 + 1.0)) < 1e-6, it.data.coord_min

# clear all
it.set_downsample([1,1,1]); it.set_offset([0,0,0]); it.set_transpose(None)
rpt("all cleared")
assert it.data.shape == (10, 8, 6)

# 7) Bin guides on/off.
# The bin extents are pyimagetool's own BinningLine.bin1/bin2 (dashed, kept at
# cursor +/- binwidth/2 internally). set_bin_guides is a master toggle on top of
# BinningLine's own "binwidth > delta" gate -- there is no separate overlay.
assert not hasattr(it, '_bin_guide_lines'), "custom overlay should be gone"


def all_bin_lines():
    return [bl for lines in it.pg_win.cursor_lines.values() for bl in lines]


def bins_visible():
    return [bl.bin1.isVisible() for bl in all_bin_lines()]


cursor = it.pg_win.cursor
it.set_bin_guides(True)
assert all(bl._bins_enabled for bl in all_bin_lines())
# no real binning yet (binwidth == delta) -> nothing drawn
assert not any(bins_visible()), "zero-width bins must not draw lines on the cursor"
print(f"bin guides on, no binning: {len(all_bin_lines())} cursors, none drawn")

# interior cursor, so the bin extents are not clamped by the axis bounds
for axis, pos in enumerate([0.5, 0.0, 9.0]):
    cursor.set_pos(axis, pos)
for axis, bw in enumerate([0.4, 2.0, 4.0]):
    cursor.set_binwidth(axis, bw)
assert all(bins_visible()), "real binning must draw bin extents"
for bl in all_bin_lines():
    half = bl._binwidth / 2.0
    assert abs(bl.bin1.value() - (bl.line.value() - half)) < 1e-9
    assert abs(bl.bin2.value() - (bl.line.value() + half)) < 1e-9
print("bin extents drawn at cursor +/- binwidth/2")

it.set_bin_guides(False)
assert not any(bins_visible())
print("bin guides off ok")

# 8) Bin guides survive a recompute (reset rebuilds the BinningLine objects)
it.set_bin_guides(True)
it.set_transpose([2, 1, 0])  # triggers reset -> _apply_bin_guides
assert all(bl._bins_enabled for bl in all_bin_lines())
print(f"guides re-applied after transpose: {len(all_bin_lines())} cursors")
it.set_transpose(None)

# 9) Axes tab inline axis-order combo (the restored supertools axis swap)
at = it.tabs_widget.axes_tab
assert at.order_combo.count() == 6
assert at.order_combo.currentText() == "x, y, z"

at.order_combo.setCurrentIndex(at.order_perms.index((2, 1, 0)))
assert tuple(it.data.dims) == ('z', 'y', 'x'), it.data.dims
assert it.data.shape == (6, 8, 10), it.data.shape
print(f"order combo -> {at.order_combo.currentText()}: {it.data.shape}")

# identity clears the transpose step rather than carrying a no-op permutation
at.order_combo.setCurrentIndex(at.order_perms.index((0, 1, 2)))
assert it._p_transpose is None, it._p_transpose
assert tuple(it.data.dims) == ('x', 'y', 'z')

# programmatic changes show up in the combo, without re-emitting
it.set_transpose([1, 2, 0])
assert at.order_combo.currentText() == "y, z, x", at.order_combo.currentText()
_hits = []
at.transpose_request.connect(_hits.append)
at.order_combo.setCurrentIndex(at.order_perms.index((0, 2, 1)))
assert _hits == [[0, 2, 1]], _hits
print("combo <-> set_transpose stay in sync, one request per change")
it.set_transpose(None)

# 10) Whole-cube export: the file must equal the live processed view
import json, tempfile
it.set_downsample([2, 1, 1])
it.set_normalize((2, 5.0, 9.0, 'divide', 0.0))
it.set_rotate(('xy', 30.0))
it.set_offset([1.0, 0.0, -5.0])
it.set_transpose([2, 1, 0])
live = it.data

_tmp = tempfile.mkdtemp()
_p = it.export_cube(os.path.join(_tmp, 'cube'))
_d = np.load(_p)
assert _d['data'].shape == live.shape, (_d['data'].shape, live.shape)
assert np.array_equal(_d['data'], np.asarray(live.data)), "export != displayed cube"
assert list(_d['dims']) == [str(x) for x in live.dims], list(_d['dims'])
for _i, _ax in enumerate(live.axes):
    assert np.allclose(_d['axis%d' % _i], _ax), _i
print(f"export_cube: {_d['data'].shape} {list(_d['dims'])} matches the live view")

_how = json.loads(str(_d['transforms']))
assert _how['downsample'] == [2, 1, 1]
assert _how['rotate'] == ['xy', 30.0]
assert _how['offset'] == [1.0, 0.0, -5.0]
assert _how['transpose'] == [2, 1, 0]
assert _how['normalize'][0] == 2 and _how['normalize'][3] == 'divide'
assert _how['orig_shape'] == [10, 8, 6] and _how['orig_dims'] == ['x', 'y', 'z']
assert 'transforms' not in np.load(
    it.export_cube(os.path.join(_tmp, 'bare'), include_transforms=False)).files
print("transform record written, and omittable")

# get('cube') is get_cube(), and neither aliases the live data
_c = it.get('cube')
assert np.array_equal(_c.data, it.get_cube().data)
_c.data[(0,) * _c.ndim] = -12345.0
assert it.data.data[(0,) * it.data.ndim] != -12345.0, "get_cube must return a copy"

# per-plot slices name the cube axes they actually show (not slot-generic
# 'x','y'), so exported slices are labelled correctly under an axis reorder
for _k, _ij in [('xy', (0, 1)), ('xz', (0, 2)), ('zy', (2, 1))]:
    if _k in it.pg_win.imgs:
        _want = tuple(str(live.dims[_i]) for _i in _ij)
        assert tuple(it.get(_k).dims) == _want, (_k, it.get(_k).dims, _want)
print("per-plot slice dims name the real cube axes")

# the Info tab's Save-cube button is wired to the dialog.
# NB: never click() it in a test -- it opens a modal QFileDialog and blocks.
_info = it.tabs_widget.info_tab
assert _info.receivers(_info.export_cube_request) == 1
print("Info tab 'Save cube' button wired to export_cube_dialog")

print("\nALL CHECKS PASSED")
