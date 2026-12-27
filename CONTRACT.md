# labeled-array — contract

Labeled N-d `f64` arrays: named dimensions with `f64` coordinates, label
selection, alignment/broadcasting arithmetic, reductions, groupby,
rolling, interpolation. Zero dependencies, MIT.

## Example

Identical code in `examples/contract_example.rs` (compile-verified):

```rust
use labeled_array::DataArray;
let field = DataArray::new("sst",
    vec![("time", vec![0.0, 1.0]), ("lat", vec![57.0, 58.0])],
    vec![10.0, 8.0, 12.0, 9.0]).unwrap();
let clim = DataArray::new("clim", vec![("lat", vec![57.0, 58.0])],
    vec![10.0, 8.5]).unwrap();
let anomaly = field.sub(&clim).unwrap();
assert_eq!(anomaly.data(), &[0.0, -0.5, 2.0, 0.5]);
```

## Public signatures

```rust
pub enum Join { Inner }
pub struct Dim { pub name: String, pub coords: Vec<f64> }
pub enum Refusal { ShapeMismatch { expected: usize, actual: usize },
  UnknownDim(String), DuplicateDim(String), CoordMismatch { dim: String },
  LabelNotFound { dim: String, label: f64 }, EmptySelection { dim: String },
  NonMonotonicCoord { dim: String },
  IndexOutOfBounds { dim: String, index: usize, len: usize },
  Extrapolation { dim: String, label: f64 }, BadArgument(String) }
impl DataArray {
  new(&str, Vec<(&str, Vec<f64>)>, Vec<f64>) -> Result<DataArray, Refusal>;
  name(&self) -> &str; dims(&self) -> &[Dim]; dim_names(&self) -> Vec<&str>;
  shape(&self) -> Vec<usize>; size(&self) -> usize; data(&self) -> &[f64];
  coords(&self, &str) -> Option<&[f64]>;
  set_attr(&mut self, &str, &str); attr(&self, &str) -> Option<&str>;
  get(&self, &[usize]) -> Option<f64>;
  sel/sel_nearest(&self, &str, f64) -> Result<DataArray, Refusal>;
  isel(&self, &str, usize) -> Result<DataArray, Refusal>;
  slice(&self, &str, f64, f64) -> Result<DataArray, Refusal>;
  rename_dim(&self, &str, &str) -> Result<DataArray, Refusal>;
  transpose(&self, &[&str]) -> Result<DataArray, Refusal>;
  map(&self, impl Fn(f64) -> f64) -> DataArray;
  where_mask(&self, impl Fn(f64) -> bool, f64) -> DataArray;
  mean_dim/mean_dim_skipna/sum_dim/min_dim/max_dim/std_dim(&self, &str)
      -> Result<DataArray, Refusal>;
  mean(&self) -> f64; sum(&self) -> f64;
  diff/cumsum(&self, &str) -> Result<DataArray, Refusal>;
  rolling_mean(&self, &str, usize) -> Result<DataArray, Refusal>;
  groupby_mean(&self, &str, &[f64]) -> Result<DataArray, Refusal>;
  interp(&self, &str, &[f64]) -> Result<DataArray, Refusal>;
  align(&self, &DataArray, Join) -> Result<(DataArray, DataArray), Refusal>;
  add/sub/mul/div(&self, &DataArray) -> Result<DataArray, Refusal> }
```

## Refusals / errors

Shape/duplicate-dim at construction; unknown dim; `CoordMismatch` when
shared-dim coordinates differ in arithmetic (align first — position is
never meaning); exact `sel` label absent; empty slice/alignment;
non-monotonic coords for slice/interp; extrapolation refused, not
clamped; bad window/group arguments. No panics on data input.

## Invariants guaranteed

- Arithmetic matches dimensions by name; operand dimension order is
  irrelevant; missing dimensions broadcast.
- Coordinates are checked, never assumed: mismatched shared coordinates
  refuse instead of silently aligning by position.
- `sel` is exact; approximate matching is the separately named
  `sel_nearest`. Interpolation never extrapolates.
- Attributes propagate from the left operand through operations.

## When NOT to use

String/datetime coordinates, chunked or lazy out-of-core data,
NetCDF/Zarr IO, or a Dataset of many variables with shared coordinates:
use Python Xarray. Plain dense linear algebra without labels: use a
matrix crate — labels here are the point, and they cost copies.
