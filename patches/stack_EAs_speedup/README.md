# `stack_EAs` speedup + `BE=False` fix — bookkeeping

Two changes to `iexplot/pynData/pynData_ARPES.py`, both in the path
`IEXdata.stack_mdaEA(...)` spends effectively all of its time in
(`make_EA_list` only reindexes EA objects already in memory — no file I/O):

1. **A speedup of `stack_EAs`** (5–14×, growing with the number of scans).
   Behaviour-preserving: outputs are bit-for-bit identical.
2. **A bug fix in `_stack_Escale`** so `BE=False` produces a real kinetic-energy
   axis instead of an empty one. This *does* change output — that path returned
   no data before.

## Part 1 — the speedup

### What was slow

1. **Quadratic stacking.** The loop grew the result with
   `np.dstack((stack, img_interp))` (`np.vstack` for `EDConly`) on every
   iteration. Each call allocates a whole new array and recopies everything
   accumulated so far, so building an N-scan stack copies O(N²) data. This is
   why large Fermi maps got disproportionately slow.

2. **2-D scattered interpolation to do a 1-D job.** For each scan it built a
   full `np.meshgrid` of the target grid, flattened it to a list of
   `nAngle × nEnergy` scattered points, and called `interpolate.interpn`. But
   the target angle grid *is* the source angle grid (`angle_scale =
   EA_list[0].scale['y']`) — only the energy axis is being resampled, because
   each scan sits on a slightly different `E_scale`.

### What changed

- A new module-level helper `_interp_E(x_original, values, E_scale)` does a
  linear interpolation along the **last** axis (energy) with
  `scipy.interpolate.interp1d(..., axis=-1)`, filling out-of-range with `nan`
  exactly as the `interpn` call did. BE scales run descending (`BE = hv +
  E_offset - KE - wk`), so it flips to ascending first; both are views, so the
  flip is free.
- `stack_EAs` uses that 1-D path when `np.array_equal(y_original,
  angle_scale)`, and **falls back to the original `interpn` call** when a scan's
  angle scale genuinely differs. Both paths are covered by the tests.
- The stack is written into **one preallocated array** (`stack[..., i] = ...`)
  instead of being grown in the loop. This also halves peak memory: no
  intermediate copy of the whole cube.
- The single-scan case (`len(EA_list) == 1`) still returns the bare
  interpolated array, preserving the old shape (see *Still outstanding* below).

### Measured

`tests/bench_stack_EAs.py`, 600 angle × 1000 energy images, this laptop:

| scans | before | after | speedup |
|------:|-------:|------:|--------:|
|  20   |  0.49s | 0.10s |  4.8×   |
|  60   |  2.29s | 0.39s |  5.9×   |
| 120   |  7.01s | 0.77s |  9.1×   |
| 240   | 26.38s | 1.92s | 13.8×   |

The speedup grows with the number of scans because the quadratic term is gone —
the new path scales linearly. `EDConly=True` is ~1.1× (it was already a 1-D
interpolation, and EDCs are small; only the quadratic `vstack` was removed).

## Part 2 — the `BE=False` fix

### The bug

`_stack_Escale` takes a `BE` argument but hardcoded `EA_Escale(EA, BE=True)`
internally, so the limits and `E_delta` were always read off the *binding*
energy scale. Because `BE = hv + E_offset - KE - wk`, that scale runs
**descending**, i.e. `E_delta < 0`. The `BE=False` branch then evaluated

```python
E_scale = np.arange(E_min, E_max, E_delta)   # ascending range, negative step
```

which returns an **empty array**. The stack came back shaped `(nAngle, 0, N)`:
`stack_mdaEA(..., BE=False)` silently produced no data at all.

### The fix

One line — honour the argument:

```python
E_scale, E_unit = EA_Escale(EA, BE=BE)
```

With `BE=False` the scale is now the ascending kinetic-energy one, `E_delta` is
positive, and `np.arange(E_min, E_max, E_delta)` spans the union of the scans'
KE ranges at the source delta. `BE=True` is untouched — it already passed
`BE=True`, so it takes the identical branch as before.

`_stack_Escale` has exactly one caller (`stack_EAs`), which already forwarded
`BE` correctly, so nothing else is affected.

Not changed: `E_offset` still shifts only the BE scale (`KE_to_BE` applies it
there), so it has no effect under `BE=False`. That matches how the offset is
defined, but it is worth knowing.

## Verify

```bash
cd /Users/ajhathakur/Packages/iexplot/patches/stack_EAs_speedup/tests
/Users/ajhathakur/miniconda3/envs/iex_env/bin/python eq_stack_EAs.py   # expect EQUIVALENT
/Users/ajhathakur/miniconda3/envs/iex_env/bin/python test_BE_false.py  # expect BE=False FIX VERIFIED
/Users/ajhathakur/miniconda3/envs/iex_env/bin/python bench_stack_EAs.py
```

`eq_stack_EAs.py` holds the pre-speedup implementation verbatim as
`stack_EAs_old` and compares it against the live one over BE/KE, `EDConly`
on/off, matching and mismatching angle scales, `E_offset`, and N = 1/5/6/12.
Cases that raise are compared too (same exception from both), so the rewrite is
pinned even where the original was broken. Note `stack_EAs_old` calls the *live*
`_stack_Escale`, so it pins the stacking/interpolation rewrite only — which is
what it is for. Before the `BE=False` fix the KE rows of that harness compared
two empty arrays; they now compare real data, so the harness got stronger.

`test_BE_false.py` reproduces the pre-fix `_stack_Escale` locally to show the
empty axis, then checks that the KE axis ascends, spans the scans' union at the
source delta, is not all-nan, and matches a direct `np.interp` of a source scan;
that `BE=True` output is byte-identical to before; that the KE and BE axes
describe the same physical window; and that `EDConly` works too.

## Still outstanding

**A single EA raises `KeyError: 'z'`.** With one scan the stack is never
stacked, so it stays 2-D, `nData` only creates `x`/`y`, and the unconditional
`nd.updateAx('z', ...)` fails. Only hit when `EA_list` has exactly one entry (a
Fermi map scan supplies many, so the common path is fine). Left alone; the
speedup reproduces it exactly, and `eq_stack_EAs.py` pins it.
