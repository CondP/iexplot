import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import numpy as np
from pyqtgraph.Qt import QtWidgets
app = QtWidgets.QApplication([])
from pyimagetool import RegularDataArray
from pyimagetool.ImageTool import ImageTool

# rotate actually changes data (3D)
d = np.random.RandomState(0).rand(12, 12, 4)
ra = RegularDataArray(d, delta=[1,1,1], coord_min=[0,0,0], dims=['x','y','z'])
it = ImageTool(ra, layout=ImageTool.LayoutComplete)
before = it.data.data.copy()
it.set_rotate(('xy', 30.0))
after = it.data.data
assert it.data.shape == before.shape
assert not np.allclose(before, after), "rotate did not change data"
print("3D rotate 30deg changed data, shape preserved:", it.data.shape)

# 2D data: only 'xy' plane available; construct + downsample + transpose + guides
d2 = np.arange(60.0).reshape(10, 6)
ra2 = RegularDataArray(d2, delta=[0.2, 1.0], coord_min=[-1.0, 3.0], dims=['x', 'y'])
it2 = ImageTool(ra2, layout=ImageTool.LayoutComplete)
assert it2.data.shape == (10, 6)
it2.set_downsample([2, 1]); assert it2.data.shape == (5, 6), it2.data.shape
it2.set_downsample([1, 1])
it2.set_rotate(('xy', 45.0)); assert it2.data.shape == (10, 6)
it2.set_rotate(None)
it2.set_transpose([1, 0]); assert tuple(it2.data.dims) == ('y', 'x')
it2.set_transpose(None)
_bl2 = [bl for lines in it2.pg_win.cursor_lines.values() for bl in lines]
assert _bl2
it2.set_bin_guides(True)
it2.pg_win.cursor.set_binwidth(0, 1.0)   # delta 0.2 -> real binning
assert all(bl._bins_enabled for bl in _bl2)
assert any(bl.bin1.isVisible() for bl in _bl2)
it2.set_bin_guides(False)
assert not any(bl.bin1.isVisible() for bl in _bl2)
print("2D cube: all transforms + guides OK")

# No tab control may be laid out smaller than its sizeHint -- that is what
# clips label / spin box / button text. Checked at 2D, 3D and 4D since the
# Offsets, Downsample and Binning grids all grow a row every two dimensions.
_TEXTY = (QtWidgets.QLabel, QtWidgets.QPushButton, QtWidgets.QCheckBox,
          QtWidgets.QComboBox, QtWidgets.QAbstractSpinBox)
for shape, lay in [((40, 30), ImageTool.LayoutSimple),
                   ((30, 20, 10), ImageTool.LayoutComplete),
                   ((12, 10, 8, 6), ImageTool.LayoutSimple)]:
    itl = ImageTool(RegularDataArray(np.zeros(shape)), layout=lay)
    itl.resize(1000, 800)
    itl.show()
    app.processEvents()
    tabs = itl.tabs_widget.tabs
    clipped = []
    for i in range(tabs.count()):
        tabs.setCurrentIndex(i)
        app.processEvents()
        for c in tabs.widget(i).findChildren(_TEXTY):
            if not c.isVisible():
                continue
            sh = c.sizeHint()
            if c.width() < sh.width() or c.height() < sh.height():
                clipped.append(f"{tabs.tabText(i)}/{type(c).__name__} "
                               f"{c.width()}x{c.height()} < {sh.width()}x{sh.height()}")
    assert not clipped, f"ndim={len(shape)} clipped controls: {clipped[:5]}"
    print(f"ndim={len(shape)}: tab strip {tabs.height()}px, no clipped controls")

print("\nSUPPLEMENTAL CHECKS PASSED")
