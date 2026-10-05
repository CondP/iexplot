"""
Regression test for the BE=False fix in _stack_Escale (see ../README.md).

Before: _stack_Escale hardcoded EA_Escale(EA, BE=True), so with BE=False the
limits and delta came from the descending binding-energy scale and
np.arange(E_min, E_max, negative_delta) returned an EMPTY array -- the stack
came back with a zero-length energy axis and no data.
"""
import sys
import numpy as np
from eq_stack_EAs import make, stack_EAs_old

M = sys.modules['iexplot.pynData.pynData_ARPES']
stack_EAs = M.stack_EAs
_stack_Escale = M._stack_Escale
EA_Escale = M.EA_Escale


def _stack_Escale_prefix(EA_list, BE=True, **kwargs):
    """The pre-fix version, verbatim: note the hardcoded BE=True."""
    for n, EA in enumerate(EA_list):
        if 'E_offsets' in kwargs:
            EA.set_E_offset(kwargs['E_offsets'][n])
        E_scale, E_unit = EA_Escale(EA, BE=True)
        if n == 0:
            E_min = np.min(E_scale); E_max = np.max(E_scale)
        E_min = min(E_min, np.min(E_scale))
        E_max = max(E_max, np.max(E_scale))
    E_delta = E_scale[1] - E_scale[0]
    if BE:
        E_scale = np.arange(E_max, E_min, E_delta)
    else:
        E_scale = np.arange(E_min, E_max, E_delta)
    return E_scale, E_unit

n, nE, nAng = 6, 60, 20
eas = make(n, nE=nE, nAng=nAng)
ss = np.arange(n, dtype=float)
hv, wk = eas[0].hv, eas[0].wk

# --- the old behaviour is what we are fixing ------------------------------
# (stack_EAs_old imports the live _stack_Escale, so reproduce the pre-fix one)
_pre, _ = _stack_Escale_prefix(make(n, nE=nE, nAng=nAng), BE=False)
assert _pre.size == 0, f"expected the old bug, got size {_pre.size}"
print(f"pre-fix _stack_Escale(BE=False) -> size {_pre.size}  <- empty axis (the bug)")
_pre_be, _ = _stack_Escale_prefix(make(n, nE=nE, nAng=nAng), BE=True)
_now_be, _ = _stack_Escale(make(n, nE=nE, nAng=nAng), BE=True)
assert np.allclose(_pre_be, _now_be), "BE=True must be untouched by the fix"
print(f"pre-fix _stack_Escale(BE=True)  -> size {_pre_be.size}, unchanged by the fix")

# --- KE ---------------------------------------------------------------------
ke = stack_EAs(make(n, nE=nE, nAng=nAng), ss, 'scanNum', BE=False)
E = np.asarray(ke.scale['x'])
assert E.size > 0, "KE axis is still empty"
assert ke.data.shape == (nAng, E.size, n), ke.data.shape
assert np.all(np.diff(E) > 0), "KE axis should ascend"
print(f"new BE=False: {ke.data.shape}  E = [{E[0]:.3f} .. {E[-1]:.3f}] ascending")

# the axis must span the union of the scans' own KE scales, at their delta
KE_all = np.concatenate([np.asarray(e.KEscale) for e in eas])
delta = np.asarray(eas[0].KEscale)[1] - np.asarray(eas[0].KEscale)[0]
assert np.isclose(E[0], KE_all.min()), (E[0], KE_all.min())
assert E[-1] <= KE_all.max() + 1e-12 and E[-1] > KE_all.max() - abs(delta)
assert np.allclose(np.diff(E), delta), "KE axis must keep the source delta"
print(f"KE axis spans the scans' union [{KE_all.min():.3f}, {KE_all.max():.3f}] at delta {delta:.4f}")

# and the data must actually be the measured values, not all-nan
interior = ke.data[:, 1:-1, :]
assert np.isfinite(interior).any(), "KE stack is all-nan"
assert np.isfinite(ke.data).mean() > 0.5, np.isfinite(ke.data).mean()
print(f"KE stack finite fraction {np.isfinite(ke.data).mean():.2f}")

# spot-check a value against the source scan by direct interpolation
i_scan, i_ang = 2, 5
want = np.interp(E, np.asarray(eas[i_scan].KEscale), eas[i_scan].data[i_ang],
                 left=np.nan, right=np.nan)
got = ke.data[i_ang, :, i_scan]
ok = np.isfinite(want) & np.isfinite(got)
assert ok.sum() > 0.5 * E.size
assert np.allclose(want[ok], got[ok], rtol=1e-10, atol=1e-10)
print(f"values match a direct np.interp of scan {i_scan}, row {i_ang} ({ok.sum()}/{E.size} pts)")

# --- BE is unchanged by the fix --------------------------------------------
be_old = stack_EAs_old(make(n, nE=nE, nAng=nAng), ss, 'scanNum', BE=True)
be_new = stack_EAs(make(n, nE=nE, nAng=nAng), ss, 'scanNum', BE=True)
assert be_new.data.shape == be_old.data.shape
assert np.allclose(be_new.data, be_old.data, equal_nan=True, rtol=1e-12, atol=1e-12)
assert np.allclose(be_new.scale['x'], be_old.scale['x'])
print(f"BE=True unchanged: {be_new.data.shape}")

# --- KE and BE describe the same measurement --------------------------------
# BE = hv - wk - KE, so the two axes must cover the same physical window
be_E = np.asarray(be_new.scale['x'])
assert np.isclose(hv - wk - be_E.max(), E.min(), atol=abs(delta))
assert np.isclose(hv - wk - be_E.min(), E.max(), atol=abs(delta))
assert be_new.data.shape == ke.data.shape
print(f"KE and BE axes describe the same window (hv={hv}, wk={wk})")

# --- EDConly, and _stack_Escale directly ------------------------------------
edc = stack_EAs(make(n, nE=nE, nAng=nAng), ss, 'scanNum', BE=False, EDConly=True)
assert edc.data.shape == (n, E.size), edc.data.shape
assert np.isfinite(edc.data).mean() > 0.5
print(f"EDConly BE=False: {edc.data.shape}")

for flag in (True, False):
    s, _u = _stack_Escale(make(n, nE=nE, nAng=nAng), BE=flag)
    assert s.size > 0, f"_stack_Escale(BE={flag}) empty"
    assert (np.all(np.diff(s) < 0) if flag else np.all(np.diff(s) > 0))
print("_stack_Escale returns a non-empty, correctly-ordered axis for both BE and KE")

print("\nBE=False FIX VERIFIED")
