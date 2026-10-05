"""
supertools - an interactive superset of pyimagetool's `tools` container.

Provides `supertools.new(d)`, which opens an enhanced ImageTool window with a
real-time control panel offering three live transforms applied on top of the
pristine data (no re-interpolation, pure numpy on the already-regular array):

    1. Downsampling  - integer block-averaging (binning) per axis.
    2. Axis swapping  - reorder the x/y/z axes for viewing.
    3. Normalization  - pick one axis, define a coordinate range on it, and
                        divide (or subtract) every slice by the mean profile
                        computed over that range (i.e. the other axes are
                        normalized on that range).

The pipeline order is:  original -> downsample -> normalize -> axis-swap.
Downsample and normalize operate in the ORIGINAL axis order (so the
normalization axis selector is stable); the axis-swap is a pure view reorder
applied last.

Usage (mirrors pyimagetool.tools):
    from iexplot.IEX_pkg.supertools import supertools
    supertools.new(d)          # d = pynData object or RegularDataArray

Exporting data + scales together:
    Any plot (image or line profile) of a SuperImageTool can be pulled out with
    its coordinate scales attached, so a 2-D view round-trips without the GUI:

        ra  = supertools.get(0, 'xy')      # RegularDataArray (image)
        ra.data, ra.axes[0], ra.axes[1], ra.dims
        supertools.save(0, 'view.npz', 'xy')   # -> data + axis0/axis1 + dims

    The exported array reflects the LIVE view (downsample / normalize / axis-
    swap already applied). Valid `plot` names: 3-D images 'xy','xz','zy' and
    line profiles 'x','y','z'; 2-D image 'xy' and line profiles 'x','y'. The
    same save_ra() helper backs the native-`tools` exporters in Plot_IT.py.

Design note: pyimagetool's in-place reset paths are all broken in this build
(ImageTool.reset references the non-existent QtWidgets.QBox.Layout, and
TabsWidget.reset references attributes that live on its sub-tabs), so live
updates are driven by rebuilding the embedded ImageTool and swapping it into
the layout (see SuperImageTool._apply). Control changes are user-paced, so
the rebuild cost is negligible.
"""

import re
import itertools
import numpy as np

from pyqtgraph.Qt import QtCore, QtWidgets

from pyimagetool import ImageTool, RegularDataArray
from pyimagetool.PGImageTool import PGImageTool

# match pyimagetool.imagetool(): full layout (main image + both perpendicular
# cuts + line profiles), not the single-image LayoutSimple default.
_IT_LAYOUT = PGImageTool.LayoutComplete


# ---------------------------------------------------------------------------
# Transform helpers - all operate on / return a RegularDataArray
# ---------------------------------------------------------------------------
def _downsample_ra(ra, bins):
    """
    Integer block-average (bin) a RegularDataArray.

    bins = list of integer factors, one per axis (1 = no binning).
    Trailing pixels that don't fill a whole block are trimmed.
    Scale is preserved: new delta = delta*f, new coord_min shifts to the
    center of the first block.
    """
    data = np.asarray(ra.data, float)
    ndim = data.ndim
    coord_min = list(np.asarray(ra.coord_min, float))
    delta = list(np.asarray(ra.delta, float))

    for a in range(ndim):
        f = int(bins[a]) if a < len(bins) else 1
        if f <= 1:
            continue
        n = data.shape[a]
        nb = n // f
        if nb == 0:
            continue
        sl = [slice(None)] * ndim
        sl[a] = slice(0, nb * f)
        data = data[tuple(sl)]
        new_shape = list(data.shape)
        new_shape[a:a + 1] = [nb, f]
        data = data.reshape(new_shape).mean(axis=a + 1)
        coord_min[a] = ra.coord_min[a] + ra.delta[a] * (f - 1) / 2.0
        delta[a] = ra.delta[a] * f

    return RegularDataArray(data.astype(np.float32), delta=delta,
                            coord_min=coord_min, dims=ra.dims, name=ra.name)


def _normalize_ra(ra, axis, lo, hi, mode='divide', thresh_frac=0.0):
    """
    Normalize a RegularDataArray using a coordinate range on one axis.

    A profile is formed by averaging the data over [lo, hi] along `axis`
    (collapsing that axis to length 1); every slice is then divided by
    (or has subtracted) that profile, broadcasting back over `axis`.

    axis = integer axis index (original order).
    lo, hi = coordinate bounds on that axis.
    mode = 'divide' or 'subtract'.
    thresh_frac = divide-mode floor, as a fraction (0-1) of the profile's
        peak value. Where the profile is at or below this floor (e.g. pixels
        outside the detector's acceptance, which carry only noise), the output
        is set to 0 rather than amplified by division through a near-zero
        divisor. Ignored for subtract mode.
    """
    data = np.asarray(ra.data, float)
    coords = np.asarray(ra.axes[axis], float)
    if hi < lo:
        lo, hi = hi, lo
    mask = (coords >= lo) & (coords <= hi)
    if not mask.any():
        return ra  # nothing selected -> no-op

    factor = np.compress(mask, data, axis=axis).mean(axis=axis, keepdims=True)

    if mode == 'subtract':
        out = data - factor
    else:  # divide
        fmax = float(np.nanmax(factor)) if factor.size else 0.0
        floor = thresh_frac * fmax
        good = factor > floor
        safe = np.where(good, factor, 1.0)
        out = data / safe
        # zero out sub-threshold (no-signal / off-detector) regions so their
        # near-zero divisor doesn't amplify noise into the normalized map
        out = np.where(np.broadcast_to(good, out.shape), out, 0.0)

    return RegularDataArray(out.astype(np.float32), delta=ra.delta,
                            coord_min=ra.coord_min, dims=ra.dims, name=ra.name)


# ---------------------------------------------------------------------------
# Export helpers - data + scales together to a .npz archive
# ---------------------------------------------------------------------------
def _ra_export_dict(obj, prefix=''):
    """
    Build a flat dict of numpy arrays (data + per-axis coordinate scales)
    describing a single plot, ready for np.savez.

    obj = a RegularDataArray (image / N-d slice) OR an (x, y) tuple as returned
          by ImageTool.get() for a 1-D line profile.
    prefix = key prefix (e.g. 'xy_') used when packing several plots together.

    Keys: <prefix>data, <prefix>axis0 .. <prefix>axisN (one per dimension),
    <prefix>dims.
    """
    out = {}
    if isinstance(obj, RegularDataArray):
        out[prefix + 'data'] = np.asarray(obj.data)
        for i, ax in enumerate(obj.axes):
            out[prefix + 'axis%d' % i] = np.asarray(ax)
        out[prefix + 'dims'] = np.asarray(list(obj.dims))
    else:
        # line profile: ImageTool.get() returns (xData, yData)
        x, y = obj
        out[prefix + 'data'] = np.asarray(y)
        out[prefix + 'axis0'] = np.asarray(x)
        out[prefix + 'dims'] = np.asarray(['x'])
    return out


def save_ra(obj, path):
    """
    Save a RegularDataArray (or an (x, y) line tuple) to a .npz archive holding
    the data together with its coordinate scales, so a 2-D plot round-trips
    without the GUI. Shared by supertools and the native-`tools` exporters.

    obj = RegularDataArray (image) or (x, y) tuple (line profile).
    path = output path; '.npz' is appended if missing.

    Reload with:
        d = np.load(path)
        img = d['data']; x = d['axis0']; y = d['axis1']; dims = d['dims']
    """
    if not str(path).endswith('.npz'):
        path = str(path) + '.npz'
    np.savez(path, **_ra_export_dict(obj))
    print('saved ' + path)
    return path


# ---------------------------------------------------------------------------
# SuperImageTool - ImageTool + live control panel
# ---------------------------------------------------------------------------
class SuperImageTool(QtWidgets.QWidget):
    """An ImageTool wrapped with a live downsample / axis-swap / normalize panel."""

    def __init__(self, ra, parent=None):
        super().__init__(parent)
        self._orig = ra                      # pristine RegularDataArray
        self.ndim = ra.data.ndim
        self.name = None
        # suppress live recompute while widgets are being wired up; the initial
        # view already shows the pristine data, so no rebuild is needed until
        # the user actually changes a control.
        self._building = True

        # Persistent controls panel, wrapped in a horizontal scroll area so the
        # wide control row scrolls sideways inside the (fixed-height) tab strip
        # rather than being clipped on a narrow window. This widget is built
        # ONCE and re-parented into each rebuilt ImageTool's tab widget, so its
        # state (spin/combo values, connections) survives live recomputes.
        controls = self._build_controls()
        self._controls = QtWidgets.QScrollArea()
        self._controls.setWidget(controls)
        self._controls.setWidgetResizable(True)
        self._controls.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._controls.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self._controls.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)

        # embedded ImageTool (built on the pristine data); the supertools panel
        # rides along as an extra tab beside Info / Colors / Axes / Bin.
        self.it = ImageTool(ra, layout=_IT_LAYOUT)
        self.it.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                              QtWidgets.QSizePolicy.Expanding)
        self._inject_controls_tab(self.it)

        # the wrapper holds only the ImageTool full-bleed, so the window resizes
        # exactly like a bare ImageTool.
        self.setLayout(QtWidgets.QVBoxLayout())
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.layout().addWidget(self.it)

        self._building = False  # live updates now allowed

    def _inject_controls_tab(self, it, make_current=False):
        """Add the persistent supertools panel as a tab in `it`'s TabsWidget."""
        tabs = it.tabs_widget.tabs
        idx = tabs.addTab(self._controls, "SuperTools")
        if make_current:
            tabs.setCurrentIndex(idx)
        return idx

    # -- controls -----------------------------------------------------------
    def _build_controls(self):
        dims = list(self._orig.dims)
        box = QtWidgets.QGroupBox("supertools")
        box.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                          QtWidgets.QSizePolicy.Fixed)
        outer = QtWidgets.QHBoxLayout()
        box.setLayout(outer)

        # --- downsample group ---
        ds_box = QtWidgets.QGroupBox("downsample (bin)")
        ds_lay = QtWidgets.QHBoxLayout()
        ds_box.setLayout(ds_lay)
        self._bin_spins = []
        for i in range(self.ndim):
            ds_lay.addWidget(QtWidgets.QLabel(dims[i]))
            sb = QtWidgets.QSpinBox()
            sb.setMinimum(1)
            # cap the factor so the axis never bins below 2 pixels: a size-1
            # axis squeezes to a degenerate image that crashes pyqtgraph.
            sb.setMaximum(max(1, self._orig.data.shape[i] // 2))
            sb.setValue(1)
            sb.valueChanged.connect(self._recompute)
            ds_lay.addWidget(sb)
            self._bin_spins.append(sb)
        outer.addWidget(ds_box)

        # --- axis-swap group ---
        sw_box = QtWidgets.QGroupBox("axis order")
        sw_lay = QtWidgets.QHBoxLayout()
        sw_box.setLayout(sw_lay)
        self._perm_combo = QtWidgets.QComboBox()
        self._perms = list(itertools.permutations(range(self.ndim)))
        for tr in self._perms:
            self._perm_combo.addItem(", ".join(dims[i] for i in tr))
        self._perm_combo.setCurrentIndex(self._perms.index(tuple(range(self.ndim))))
        self._perm_combo.currentIndexChanged.connect(self._recompute)
        sw_lay.addWidget(self._perm_combo)
        outer.addWidget(sw_box)

        # --- normalize group ---
        nm_box = QtWidgets.QGroupBox("normalize")
        nm_lay = QtWidgets.QHBoxLayout()
        nm_box.setLayout(nm_lay)

        self._norm_enable = QtWidgets.QCheckBox("on")
        self._norm_enable.stateChanged.connect(self._recompute)
        nm_lay.addWidget(self._norm_enable)

        nm_lay.addWidget(QtWidgets.QLabel("axis"))
        self._norm_axis = QtWidgets.QComboBox()
        for i in range(self.ndim):
            self._norm_axis.addItem(dims[i])
        self._norm_axis.currentIndexChanged.connect(self._norm_axis_changed)
        nm_lay.addWidget(self._norm_axis)

        nm_lay.addWidget(QtWidgets.QLabel("lo"))
        self._norm_lo = QtWidgets.QDoubleSpinBox()
        self._norm_lo.setDecimals(4)
        nm_lay.addWidget(self._norm_lo)

        nm_lay.addWidget(QtWidgets.QLabel("hi"))
        self._norm_hi = QtWidgets.QDoubleSpinBox()
        self._norm_hi.setDecimals(4)
        nm_lay.addWidget(self._norm_hi)

        self._norm_mode = QtWidgets.QComboBox()
        self._norm_mode.addItems(["divide", "subtract"])
        self._norm_mode.currentIndexChanged.connect(self._recompute)
        nm_lay.addWidget(self._norm_mode)

        # divide-mode floor: pixels whose profile is <= this % of the profile
        # peak are zeroed instead of amplified (off-detector / no-signal noise)
        nm_lay.addWidget(QtWidgets.QLabel("floor %"))
        self._norm_floor = QtWidgets.QDoubleSpinBox()
        self._norm_floor.setDecimals(2)
        self._norm_floor.setRange(0.0, 100.0)
        self._norm_floor.setSingleStep(0.5)
        self._norm_floor.setValue(1.0)
        self._norm_floor.valueChanged.connect(self._recompute)
        nm_lay.addWidget(self._norm_floor)

        self._norm_lo.editingFinished.connect(self._recompute)
        self._norm_hi.editingFinished.connect(self._recompute)

        outer.addWidget(nm_box)

        self._norm_axis_changed()  # initialize lo/hi ranges
        return box

    def _norm_axis_changed(self):
        """Update the lo/hi spinbox ranges to match the selected axis extent."""
        a = self._norm_axis.currentIndex()
        coords = np.asarray(self._orig.axes[a], float)
        cmin, cmax = float(coords.min()), float(coords.max())
        for sb in (self._norm_lo, self._norm_hi):
            sb.blockSignals(True)
            sb.setRange(cmin, cmax)
            step = (cmax - cmin) / 100.0 if cmax > cmin else 1.0
            sb.setSingleStep(step)
            sb.blockSignals(False)
        self._norm_lo.blockSignals(True)
        self._norm_hi.blockSignals(True)
        self._norm_lo.setValue(cmin)
        self._norm_hi.setValue(cmax)
        self._norm_lo.blockSignals(False)
        self._norm_hi.blockSignals(False)
        self._recompute()

    # -- pipeline -----------------------------------------------------------
    def _recompute(self, *args):
        # suppress recomputes fired by control wiring during __init__, before
        # self.it and the wrapper layout exist
        if getattr(self, '_building', False):
            return
        bins = [sb.value() for sb in self._bin_spins]
        ra = _downsample_ra(self._orig, bins)

        if self._norm_enable.isChecked():
            ra = _normalize_ra(ra,
                               self._norm_axis.currentIndex(),
                               self._norm_lo.value(),
                               self._norm_hi.value(),
                               self._norm_mode.currentText(),
                               thresh_frac=self._norm_floor.value() / 100.0)

        tr = self._perms[self._perm_combo.currentIndex()]
        if tuple(tr) != tuple(range(self.ndim)):
            ra = ra.transpose(list(tr))

        self._apply(ra)

    def _apply(self, ra):
        """
        Replace the embedded ImageTool with a fresh one built on `ra`.

        pyimagetool's in-place reset paths are broken in this build
        (ImageTool.reset references QtWidgets.QBox.Layout, and
        TabsWidget.reset references attributes that live on its sub-tabs), so
        the reliable way to reflect a new shape/dims/values is to rebuild the
        ImageTool. Control changes are user-paced, so the cost is negligible.

        The persistent SuperTools controls widget is re-parented into each new
        ImageTool's tab strip via addTab, and the SuperTools tab is restored as
        the active tab if it was active before the rebuild (so touching a
        control doesn't kick the user out of the panel they're using).
        """
        was_on_controls = (
            self.it.tabs_widget.tabs.currentWidget() is self._controls
        )
        new_it = ImageTool(ra, layout=_IT_LAYOUT)
        new_it.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                             QtWidgets.QSizePolicy.Expanding)
        idx = self._inject_controls_tab(new_it)
        if was_on_controls:
            new_it.tabs_widget.tabs.setCurrentIndex(idx)
        self.layout().replaceWidget(self.it, new_it)
        self.it.setParent(None)
        self.it.deleteLater()
        self.it = new_it

    # -- export -------------------------------------------------------------
    def get(self, plot='xy'):
        """
        Return one plot of the current view with its scales attached.

        plot = which plot to grab, forwarded to the embedded ImageTool:
            3-D: images 'xy','xz','zy'; line profiles 'x','y','z'
            2-D: image 'xy'; line profiles 'x','y'
        Returns a RegularDataArray for images (use .data / .axes / .dims) or an
        (x, y) tuple for line profiles. Reflects the LIVE view (downsample /
        normalize / axis-swap already applied).
        """
        return self.it.get(plot)

    def save(self, path, plot='xy'):
        """
        Save one plot of the current (transformed) view - data + scales
        together - to a .npz archive. See get() for valid `plot` names and
        save_ra() for the file layout.
        """
        return save_ra(self.it.get(plot), path)


# ---------------------------------------------------------------------------
# SuperTool_container - mirrors pyimagetool.Tools.IT_container
# ---------------------------------------------------------------------------
class SuperTool_container:
    """Container for managing multiple SuperImageTool windows (mirrors `tools`)."""

    def __init__(self):
        self.instances = {}

    def list_all(self):
        print(self.instances.keys())

    def obj(self, IT_num):
        name = 'tool_' + str(IT_num)
        if name in self.instances:
            return self.instances[name]
        print("SuperImageTool not loaded, use .list_all() to show loaded tools")

    def show(self, IT_num):
        self.obj(IT_num).show()

    def close(self, IT_num):
        self.obj(IT_num).close()

    def kill(self, IT_num):
        obj = self.obj(IT_num)
        try:
            self.instances.pop(obj.name)
            del obj
        except Exception:
            print("tool_" + str(IT_num) + " doesn't exist")

    def get(self, IT_num, plot='xy'):
        """
        data + scales for one plot of SuperImageTool `IT_num`.
        Returns a RegularDataArray (images) or an (x, y) tuple (line profiles).
        See SuperImageTool.get() for valid `plot` names.
        """
        return self.obj(IT_num).get(plot)

    def save(self, IT_num, path, plot='xy'):
        """
        Save one plot of SuperImageTool `IT_num` (data + scales together) to a
        .npz archive. See SuperImageTool.get() for `plot` names.
        """
        return self.obj(IT_num).save(path, plot=plot)

    def _next_it(self):
        v_array = np.empty(0)
        for key in self.instances.keys():
            _, v = re.split('_', key)
            v_array = np.append(v_array, int(v))
        if v_array.shape == (0,):
            return 'tool_', 0
        return 'tool_', int(np.max(v_array)) + 1

    def _append_instance(self, tool):
        base, v_next = self._next_it()
        name = base + str(v_next)
        self.instances[name] = tool
        tool.name = name
        return name

    def _to_ra(self, d):
        """Accept a RegularDataArray or a pynData object; return a RegularDataArray."""
        if isinstance(d, RegularDataArray):
            return d
        # pynData -> RegularDataArray (lazy import to avoid circular import)
        from iexplot.IEX_pkg.Plot_IT import pynData_to_ra
        return pynData_to_ra(d)

    def new(self, d):
        """
        Open a new SuperImageTool window with live downsample / axis-swap /
        normalize controls.

        d = pynData object or pyimagetool.RegularDataArray
        """
        # ensure a Qt application exists (harmless if one already does)
        app = QtWidgets.QApplication.instance()
        if app is None:
            app = QtWidgets.QApplication([])

        ra = self._to_ra(d)
        obj = SuperImageTool(ra)
        name = self._append_instance(obj)
        obj.setWindowTitle(name)
        obj.show()
        print('Showing ' + name)


# module-level singleton (mirrors pyimagetool.tools)
supertools = SuperTool_container()
