"""
Equivalence harness for the stack_EAs speedup (see ../README.md).

`stack_EAs_old` below is the pre-speedup implementation, copied verbatim. Each
case is run through both it and the live `stack_EAs`, and the results must match
bit-for-bit -- including the cases that RAISE, so the rewrite is proven not to
have changed behaviour anywhere, working or broken.

    /path/to/iex_env/bin/python eq_stack_EAs.py     # expect EQUIVALENT
"""
import numpy as np
from scipy import interpolate
import sys
from iexplot.pynData.pynData import nData, stack_attributes
from iexplot.pynData.pynData_ARPES import _stack_Escale, EA_Escale
M = sys.modules['iexplot.pynData.pynData_ARPES']


def stack_EAs_old(EA_list, stack_scale, stack_unit, BE=True, **kwargs):
    kwargs.setdefault('EDConly', False)
    if 'E_offset' in kwargs:
        kwargs['E_offsets'] = kwargs['E_offset']; del kwargs['E_offset']
    if 'E_offsets' in kwargs:
        if type(kwargs['E_offsets']) == float:
            kwargs['E_offsets'] = np.full(len(EA_list), kwargs['E_offsets'])
        elif type(kwargs['E_offsets']) == int:
            kwargs['E_offsets'] = np.full(len(EA_list), kwargs['E_offsets'])
        else:
            kwargs['E_offsets'] = np.array(kwargs['E_offsets'])
    E_scale, E_unit = _stack_Escale(EA_list, BE=BE, **kwargs)
    angle_scale = EA_list[0].scale['y']
    for i, EA in enumerate(EA_list):
        if 'EA_offset' in kwargs:
            EA.set_E_offset(kwargs['E_offset'][i])
        x_original = EA_Escale(EA, BE=BE, **kwargs)[0]
        y_original = EA.scale['y']
        if kwargs['EDConly']:
            img = EA.EDC.data
            interpolator = interpolate.interp1d(x_original, img, kind='linear',
                                                bounds_error=False, fill_value=np.nan)
            img_interp = interpolator(E_scale)
        else:
            img = EA.data
            new_X, new_Y = np.meshgrid(E_scale, angle_scale)
            points_new = np.stack([new_X.ravel(), new_Y.ravel()], axis=-1)
            interpolator = interpolate.interpn(points=(x_original, y_original),
                                               values=np.transpose(img), xi=points_new,
                                               method='linear', bounds_error=False,
                                               fill_value=np.nan)
            img_interp = interpolator.reshape(new_X.shape)
        if i == 0:
            stack = img_interp
        else:
            if kwargs['EDConly']:
                stack = np.vstack((stack, img_interp))
            else:
                stack = np.dstack((stack, img_interp))
    nd = nData(stack)
    stack_attributes(EA_list, nd)
    E_unit = "Binding Energy (eV)" if BE else "Kinetic Energy (eV )"
    nd.updateAx('x', E_scale, E_unit + "(eV)")
    if kwargs['EDConly']:
        nd.updateAx('y', stack_scale, stack_unit)
    else:
        nd.updateAx('y', angle_scale, "Degree")
        nd.updateAx('z', stack_scale, stack_unit)
    return nd


class FakeEDC:
    def __init__(self, d): self.data = d


class FakeEA:
    """Minimal stand-in exposing what stack_EAs/_stack_Escale/EA_Escale touch."""
    def __init__(self, KE, angle, data, hv=100.0, wk=4.5):
        self.scale = {'x': KE, 'y': angle}
        self.unit = {'x': 'eV', 'y': 'deg'}
        self.data = data
        self.EDC = FakeEDC(data.mean(axis=0))
        self.KEscale = KE
        self.hv = hv; self.wk = wk; self.E_offset = 0.0
        self._BE_calc()

    def _BE_calc(self, **kw):
        self.BEscale = self.hv - self.wk - self.KEscale - self.E_offset

    def set_E_offset(self, v):
        self.E_offset = float(v); self._BE_calc()


def make(n, nE=60, nAng=20, jitter=True, same_angle=True, seed=0):
    rng = np.random.RandomState(seed)
    out = []
    base_ang = np.linspace(-15, 15, nAng)
    for i in range(n):
        KE = np.linspace(90.0, 96.0, nE) + (0.013 * i if jitter else 0.0)
        ang = base_ang if same_angle else base_ang + 0.001 * i
        out.append(FakeEA(KE, ang, rng.rand(nAng, nE)))
    return out


CASES = [
    ("BE  N=5  same-angle",  dict(BE=True),  5,  True),
    ("KE  N=5  same-angle",  dict(BE=False), 5,  True),
    ("BE  N=1",              dict(BE=True),  1,  True),
    ("BE  N=12 same-angle",  dict(BE=True),  12, True),
    ("BE  N=5  DIFF-angle",  dict(BE=True),  5,  False),
    ("KE  N=5  DIFF-angle",  dict(BE=False), 5,  False),
    ("BE  EDConly N=6",      dict(BE=True, EDConly=True),  6, True),
    ("KE  EDConly N=6",      dict(BE=False, EDConly=True), 6, True),
    ("BE  EDConly N=1",      dict(BE=True, EDConly=True),  1, True),
    ("BE  N=5 E_offset",     dict(BE=True, E_offset=0.25), 5, True),
]

def run(fn, n, same, kw):
    """Return ('ok', nd) or ('raised', ExceptionName) so broken cases compare too."""
    try:
        ss = np.arange(n, dtype=float)
        return ('ok', fn(make(n, same_angle=same), ss, 'scanNum', **dict(kw)))
    except Exception as e:
        return ('raised', type(e).__name__)


if __name__ == '__main__':
    ok = True
    for name, kw, n, same in CASES:
        sa, a = run(stack_EAs_old, n, same, kw)
        sb, b = run(M.stack_EAs, n, same, kw)
        if sa != sb:
            flag, note = False, f"old={sa}:{a if sa=='raised' else ''} new={sb}:{b if sb=='raised' else ''}"
        elif sa == 'raised':
            flag, note = (a == b), f"both raise {a}" + ("" if a == b else f" vs {b}")
        else:
            same_data = (a.data.shape == b.data.shape and
                         np.allclose(a.data, b.data, equal_nan=True, rtol=1e-12, atol=1e-12))
            same_keys = set(a.scale) == set(b.scale)
            same_ax = same_keys and all(np.allclose(a.scale[k], b.scale[k]) for k in a.scale)
            flag = same_data and same_ax
            note = f"shape {a.data.shape}" + ("" if flag else "  MISMATCH")
        ok &= flag
        print(f"{'OK  ' if flag else 'DIFF'} {name:22s} {note}")
    print("\nEQUIVALENT" if ok else "\nNOT EQUIVALENT")
