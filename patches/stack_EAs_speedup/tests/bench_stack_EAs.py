"""Benchmark: pre-speedup stack_EAs vs the live one. Run from this directory."""
import time, numpy as np, sys
from eq_stack_EAs import stack_EAs_old, make
M = sys.modules['iexplot.pynData.pynData_ARPES']

print(f"{'scans':>6} {'before':>9} {'after':>9} {'speedup':>8}   (image 600 angle x 1000 energy)")
for n in (20, 60, 120, 240):
    eas_a = make(n, nE=1000, nAng=600)
    eas_b = make(n, nE=1000, nAng=600)
    ss = np.arange(n, dtype=float)
    t = time.perf_counter(); a = stack_EAs_old(eas_a, ss, 's'); ta = time.perf_counter()-t
    t = time.perf_counter(); b = M.stack_EAs(eas_b, ss, 's');   tb = time.perf_counter()-t
    assert np.allclose(a.data, b.data, equal_nan=True)
    print(f"{n:6d} {ta:8.2f}s {tb:8.2f}s {ta/tb:7.1f}x")

print()
print(f"{'scans':>6} {'before':>9} {'after':>9} {'speedup':>8}   (EDConly)")
for n in (60, 240):
    ss = np.arange(n, dtype=float)
    t = time.perf_counter(); a = stack_EAs_old(make(n, nE=1000, nAng=600), ss, 's', EDConly=True); ta = time.perf_counter()-t
    t = time.perf_counter(); b = M.stack_EAs(make(n, nE=1000, nAng=600), ss, 's', EDConly=True);   tb = time.perf_counter()-t
    assert np.allclose(a.data, b.data, equal_nan=True)
    print(f"{n:6d} {ta:8.2f}s {tb:8.2f}s {ta/tb:7.1f}x")
