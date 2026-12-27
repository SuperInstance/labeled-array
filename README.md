# labeled-array

Labeled N-dimensional arrays for Rust: named dimensions with coordinates,
so position stops being meaning and mismatched grids refuse instead of
silently aligning by index.

## Why it exists

Scientific data is not a bare matrix. A temperature field is
`(time, lat, lon)`; its climatology is `(lat, lon)`; a station series is
`(time)`. In positional array code, subtracting climatology from field
requires the programmer to keep axis order, broadcasting rules, and
coordinate equality straight in their head — and when two grids are offset
by one latitude step, positional code produces a plausible wrong answer.
Python's Xarray made the labeled model standard for climate, ocean, and
satellite data. As of 2026-12-27 Rust has no equivalent in active use
(`labeled-array` search on crates.io: 0 hits; `xarray` crate 6.4k
downloads, stale since 2024-07 — TRENDING-SCOUT survey,
SuperInstance/synergy-brainstorming). This crate is the Xarray data model
as a zero-dependency in-memory core: dimensions have names and `f64`
coordinates, arithmetic aligns by name and checks coordinates, and every
ambiguity Xarray resolves by convention is here either explicit or
refused.

What it deliberately is not: a Dataset container, a chunked/lazy engine,
or a NetCDF/Zarr reader. One variable, in memory, labels exact.

## Theory

A `DataArray` is a row-major `f64` buffer plus an ordered list of
dimensions, each a name and a coordinate vector whose length is that
axis's extent; the buffer length must equal the product of extents
(refused otherwise). A scalar is the zero-dimension case.

**Alignment.** Binary arithmetic takes the union of dimension names
(left operand's order first). A dimension present in both operands must
have *identical* coordinates — exact `f64` equality, no tolerance —
otherwise `Refusal::CoordMismatch` names the dimension. A dimension
present in one operand broadcasts. Operand dimension order is therefore
irrelevant, and the classic offset-grid bug becomes an error message.
When intersection is what you mean, `align(other, Join::Inner)` first
restricts shared dimensions to common coordinates (refusing an empty
intersection), after which arithmetic proceeds.

**Selection.** `sel(dim, label)` is exact and drops the dimension;
approximate matching is the separately named `sel_nearest` (ties take
the lower index). `slice(dim, lo, hi)` is inclusive and requires
strictly increasing coordinates. `interp(dim, labels)` is piecewise
linear — error $O(h^2 \max|f''|/8)$ on spacing $h$ — and refuses
extrapolation rather than clamping, because a clamped edge value looks
exactly like data.

**Reductions and transforms.** `mean_dim` (NaN-propagating) and
`mean_dim_skipna` are distinct operations, as in Xarray; `sum/min/max/
std_dim` (population std) complete the set. `diff` labels differences by
their right endpoint. `rolling_mean` is centered with odd window and
partial windows at edges (Xarray `min_periods=1` behaviour, stated here
because edge semantics are where rolling means lie). `groupby_mean(dim,
groups)` takes an explicit group label per coordinate — month number per
timestamp, say — and collects non-contiguous members, replacing the
dimension's coordinates with sorted unique group labels. Making the
grouping an argument instead of a datetime accessor keeps the core free
of calendar assumptions; the caller owns the calendar.

Attributes (units, long_name, source) are string key-values propagated
from the left operand through operations.

## Worked examples

Sitka-flavoured SST (`examples/basic.rs`, measured 2026-12-27): a
12×2×2 monthly field, climatology anomaly, seasonal means, nearest-point
series.

```
anomaly mean (should be ~0): 2.220e-16
climatology at 57N: [9.0, 9.099999999999998]
Dec mean 6.55 C, Jun-Aug mean 8.55 C
```

The anomaly is `field.sub(&clim)` where `clim` is `(lat, lon)` and
`field` is `(month, lat, lon)` — broadcasting by name, no axis bookkeeping
at the call site. Its mean is zero to rounding, as the definition
requires.

Hand-checkable behaviour pinned by tests: broadcast subtraction,
coord-mismatch refusal followed by inner-join alignment recovering the
common latitude, exact vs nearest selection, groupby collecting
non-contiguous months across years, rolling-mean edge values, linear
interpolation exact on linear data and within the $h^2/8$ bound on sine,
scalar broadcast.

Proving ground ([docs/PROVING-GROUND.md](docs/PROVING-GROUND.md)):
climatology + anomaly + monthly groupby pipelines on grids up to
180×60×60 (648k elements) in 28 ms (ProArt x86_64) / 76 ms (Thor
aarch64), checksums identical across devices, anomaly means ~1e-14.
Honest note: every operation allocates a fresh array; there are no
views.

## API guide

```toml
[dependencies]
labeled-array = "0.1"
```

(Not yet on crates.io at first push; manifest version will match the
registry when the publish sequencer reaches it.)

- `DataArray::new(name, vec![("time", coords), …], data)` — construction
  with shape/duplicate checks. `dims()`, `shape()`, `coords(dim)`,
  `data()`, `get(&[i, j, …])`, `set_attr/attr`.
- Selection: `sel`, `sel_nearest`, `isel`, `slice`, `rename_dim`,
  `transpose(&["lat", "time"])`.
- Arithmetic: `add/sub/mul/div(&other)` with alignment; `map(f)`,
  `where_mask(keep, fill)`; `align(&other, Join::Inner)`.
- Reductions/transforms: `mean_dim`, `mean_dim_skipna`, `sum_dim`,
  `min_dim`, `max_dim`, `std_dim`, `mean`, `sum`, `diff`, `cumsum`,
  `rolling_mean(dim, odd_window)`, `groupby_mean(dim, &groups)`,
  `interp(dim, &labels)`.

Costs: all operations are O(elements) with small constants and one
allocation each, except `groupby_mean`, which is O(groups × elements).

## Honest limitations

- **Coordinates are `f64` only.** No string labels, no datetime type
  (use epoch days/seconds and own the calendar), no multi-index.
- **In-memory, copying.** No chunking, laziness, views, or IO formats.
  Data larger than RAM belongs to Xarray/Dask or a Zarr stack.
- Exact coordinate equality is strict by design: grids computed by
  different float paths may differ in the last bit and refuse; round
  coordinates at construction if your producer is noisy.
- One variable per array; no Dataset with shared-coordinate variables,
  no coordinate variables depending on other dimensions (2-D lat/lon
  grids are not representable).
- `f64` data only; no integer/bool dtypes, no missing-value sentinel
  beyond NaN.

## Not this? Look next

- If you need **optimal transport between distributions** (histograms
  as labeled arrays are a natural input), use
  [sinkhorn-core](https://github.com/SuperInstance/sinkhorn-core) — it
  consumes plain weight vectors and cost matrices; this crate is how you
  keep their labels straight upstream.
- If you need **simulation output with named state trajectories**, use
  [acausal-core](https://github.com/SuperInstance/acausal-core) and
  store its `Trajectory` as a `(time, variable)` array here.
- If the data is **tabular** (rows × named columns, joins, strings),
  use a dataframe; labeled N-d arrays are for gridded data where every
  dimension is an axis, not a column.

## Goes with

- [acausal-core](https://github.com/SuperInstance/acausal-core):
  trajectory → `(time, variable)` DataArray → align against measured
  series by time label, anomaly and groupby as above.
- [sinkhorn-core](https://github.com/SuperInstance/sinkhorn-core):
  labeled histograms → weight vectors + cost matrix → transport plan
  with certificates; labels reattach on the way back.
- [dcp-core](https://github.com/SuperInstance/dcp-core): gridded
  fields as optimization variables with coordinates carried through
  `x` vectors by index discipline documented at the handoff.

## Help improve / expand

- **Dataset type** (`src/lib.rs`): multiple variables sharing dimension
  coordinates, with alignment across the dataset; done = two-variable
  dataset arithmetic test where a coord mismatch in either variable
  refuses by name.
- **Outer join with NaN fill** in `align`: union of coordinates,
  missing entries NaN; done = offset-grid test where inner and outer
  results differ exactly at the non-common coordinates.
- **Weighted mean** `weighted_mean_dim(dim, &weights)` (cos-latitude
  area weighting is the canonical use); done = hand-computed two-latitude
  test.
- **CSV/JSON round-trip** for small arrays (labels + attrs preserved);
  done = round-trip equality test including attributes.

## References

- Hoyer, S. & Hamman, J. "xarray: N-D labeled arrays and datasets in
  Python," *Journal of Open Research Software* 5 (2017) — the data model
  ported here.
- The Xarray documentation (docs.xarray.dev) — alignment, groupby, and
  rolling semantics followed where this core implements them, with
  deviations stated in the text above.
- Rew, R. et al., NetCDF Climate and Forecast (CF) conventions — the
  coordinate/attribute discipline (units, standard names) that attrs
  are meant to carry.

License: MIT.
