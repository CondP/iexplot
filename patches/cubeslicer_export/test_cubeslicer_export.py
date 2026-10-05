import os, tempfile
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import numpy as np
from pyqtgraph.Qt import QtWidgets
app = QtWidgets.QApplication([])
from pyimagetool import RegularDataArray
from iexplot.IEX_pkg.cubeslicer import CubeSlicer, cubeslicer

nx, ny, nz = 24, 18, 12
ra = RegularDataArray(np.random.RandomState(0).rand(nx, ny, nz),
                      delta=[0.05, 0.04, 0.1], coord_min=[-0.6, -0.35, -0.5],
                      dims=['kx', 'ky', 'E'])
cs = CubeSlicer(ra)
cs.name = 'slicer_0'
cs.resize(1100, 620); cs.show(); app.processEvents()

# the button exists, is wired, and is laid out at its full size (no clipping)
btn, combo = cs._export_button, cs._export_combo
assert btn.isVisible() and btn.isEnabled()
assert [combo.itemText(i) for i in range(combo.count())] == ['cut', 'map', 'both']
assert combo.currentText() == 'cut'
for w in (btn, combo, cs._export_label):
    sh = w.sizeHint()
    assert w.width() >= sh.width() and w.height() >= sh.height(), \
        (type(w).__name__, w.width(), w.height(), sh.width(), sh.height())
print("export row present:", [combo.itemText(i) for i in range(combo.count())],
      f"button {btn.width()}x{btn.height()} (hint {btn.sizeHint().width()}x{btn.sizeHint().height()})")

tmp = tempfile.mkdtemp()

# --- map ------------------------------------------------------------------
m = cs.get_map()
assert m is not None, "map should exist right after construction"
p = cs.save(os.path.join(tmp, 'm'), which='map')
d = np.load(p)
assert np.array_equal(d['data'], np.asarray(m.data))
assert np.allclose(d['axis0'], m.axes[0]) and np.allclose(d['axis1'], m.axes[1])
assert list(d['dims']) == [str(x) for x in m.dims]
print("map  ->", d['data'].shape, list(d['dims']), sorted(d.files))

# --- cut ------------------------------------------------------------------
# a default ROI exists from construction, so there is already a cut; move it
# the way a user would and re-check
assert cs.get_cut() is not None, "expected a cut from the default ROI"
cs._roi.setPoints([(-0.4, -0.2), (0.3, 0.25)])
cs._update_cut()
app.processEvents()
c = cs.get_cut()
assert c is not None, "cut lost after moving the path"

# with no cut available, save() must refuse rather than write a bad file
_keep, cs._cut_ra = cs._cut_ra, None
try:
    cs.save(os.path.join(tmp, 'should_not_exist'), which='cut')
    raise AssertionError("expected a ValueError when there is no cut")
except ValueError as e:
    print("no cut ->", e)
assert not os.path.exists(os.path.join(tmp, 'should_not_exist.npz'))
cs._cut_ra = _keep
p = cs.save(os.path.join(tmp, 'c'), which='cut')
d = np.load(p)
assert np.array_equal(d['data'], np.asarray(c.data))
assert list(d['dims']) == [str(x) for x in c.dims]
print("cut  ->", d['data'].shape, list(d['dims']))

# --- both -----------------------------------------------------------------
p = cs.save(os.path.join(tmp, 'b'), which='both')
d = np.load(p)
assert sorted(d.files) == ['cut_axis0','cut_axis1','cut_data','cut_dims',
                           'map_axis0','map_axis1','map_data','map_dims'], sorted(d.files)
assert np.array_equal(d['cut_data'], np.asarray(cs.get_cut().data))
assert np.array_equal(d['map_data'], np.asarray(cs.get_map().data))
print("both ->", sorted(d.files))

# --- the handler itself, with the file dialog stubbed out -----------------
target = os.path.join(tmp, 'via_button.npz')
orig = QtWidgets.QFileDialog.getSaveFileName
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (target, ''))
try:
    combo.setCurrentText('map')
    got = cs._export_clicked()
    assert got == target, got
    assert os.path.exists(target)
    assert cs._export_label.text() == 'saved'
    assert np.array_equal(np.load(target)['data'], np.asarray(cs.get_map().data))
    print("button path ->", os.path.basename(got), "label:", cs._export_label.text())

    # cancelling the dialog must be a no-op
    QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ('', ''))
    cs._export_label.setText('')
    assert cs._export_clicked() is None
    assert cs._export_label.text() == ''
    print("cancel -> no-op")

    # a failure is reported, not swallowed (suppress the modal warning box)
    cs2 = CubeSlicer(ra); cs2.name = 'slicer_1'
    cs2._cut_ra = None                                # nothing to export
    QtWidgets.QFileDialog.getSaveFileName = staticmethod(
        lambda *a, **k: (os.path.join(tmp, 'nope.npz'), ''))
    QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: None)
    cs2._export_combo.setCurrentText('cut')
    assert cs2._export_clicked() is None
    assert cs2._export_label.text() == 'failed'
    assert not os.path.exists(os.path.join(tmp, 'nope.npz'))
    print("nothing to export -> label:", cs2._export_label.text(), "| no file written")
finally:
    QtWidgets.QFileDialog.getSaveFileName = orig

print("\nCUBESLICER EXPORT OK")
