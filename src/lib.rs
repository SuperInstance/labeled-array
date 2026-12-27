//! Labeled N-dimensional arrays: named dimensions with coordinates,
//! label-based selection, alignment, and broadcasting — the Xarray data
//! model as a zero-dependency Rust core.
//!
//! The point of labels is that *position stops being meaning*. A
//! `(time, lat, lon)` temperature field and a `(lat, lon)` climatology
//! subtract correctly because dimensions are matched by name and
//! coordinates are checked for equality, not because the programmer kept
//! axis order straight in their head. When coordinates disagree, the
//! operation is refused with the dimension named; [`DataArray::align`]
//! with [`Join::Inner`] intersects coordinates explicitly when that is
//! what you mean.
//!
//! ```
//! use labeled_array::DataArray;
//! // SST anomaly: field (time, lat) minus climatology (lat).
//! let field = DataArray::new("sst",
//!     vec![("time", vec![0.0, 1.0]), ("lat", vec![57.0, 58.0])],
//!     vec![10.0, 8.0, 12.0, 9.0]).unwrap();
//! let clim = DataArray::new("clim", vec![("lat", vec![57.0, 58.0])],
//!     vec![10.0, 8.5]).unwrap();
//! let anomaly = field.sub(&clim).unwrap();
//! assert_eq!(anomaly.data(), &[0.0, -0.5, 2.0, 0.5]);
//! let at_57 = anomaly.sel("lat", 57.0).unwrap();
//! assert_eq!(at_57.data(), &[0.0, 2.0]);
//! ```
//!
//! Coordinates are `f64` labels (time as epoch days, latitude, depth,
//! wavelength…). String coordinates, chunked/lazy storage, and NetCDF/Zarr
//! IO are out of scope for this core; see the README fence.

#![warn(missing_docs)]
#![allow(clippy::needless_range_loop)] // index arithmetic is the algorithm

use std::fmt;

/// Every way this crate says no.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// Data length does not match the product of dimension lengths.
    ShapeMismatch {
        /// Expected element count from dimensions.
        expected: usize,
        /// Actual data length supplied.
        actual: usize,
    },
    /// A dimension name was used that the array does not have.
    UnknownDim(String),
    /// A dimension name was declared twice in one array.
    DuplicateDim(String),
    /// Two arrays share a dimension whose coordinates differ; arithmetic
    /// refuses rather than aligning by position. Use
    /// [`DataArray::align`] to intersect coordinates explicitly.
    CoordMismatch {
        /// The dimension whose coordinates disagree.
        dim: String,
    },
    /// Exact label selection found no such coordinate.
    LabelNotFound {
        /// Dimension searched.
        dim: String,
        /// Label requested.
        label: f64,
    },
    /// A slice or alignment produced an empty dimension.
    EmptySelection {
        /// Dimension that became empty.
        dim: String,
    },
    /// Coordinates are not strictly increasing where the operation
    /// (slice, interpolation) requires it.
    NonMonotonicCoord {
        /// The offending dimension.
        dim: String,
    },
    /// Index selection out of range.
    IndexOutOfBounds {
        /// Dimension indexed.
        dim: String,
        /// Index requested.
        index: usize,
        /// Dimension length.
        len: usize,
    },
    /// Interpolation label outside the coordinate range (extrapolation
    /// is refused, never silently clamped).
    Extrapolation {
        /// Dimension interpolated.
        dim: String,
        /// Label requested.
        label: f64,
    },
    /// A window/group/bin argument was invalid (zero window, unsorted
    /// bin edges, group length mismatch).
    BadArgument(String),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::ShapeMismatch { expected, actual } => {
                write!(
                    f,
                    "shape mismatch: dimensions imply {expected} elements, got {actual}"
                )
            }
            Refusal::UnknownDim(d) => write!(f, "unknown dimension: {d}"),
            Refusal::DuplicateDim(d) => write!(f, "duplicate dimension: {d}"),
            Refusal::CoordMismatch { dim } => {
                write!(f, "coordinates differ on dimension {dim}; align explicitly")
            }
            Refusal::LabelNotFound { dim, label } => {
                write!(f, "label {label} not found on dimension {dim}")
            }
            Refusal::EmptySelection { dim } => write!(f, "selection empty on dimension {dim}"),
            Refusal::NonMonotonicCoord { dim } => {
                write!(f, "coordinates on {dim} are not strictly increasing")
            }
            Refusal::IndexOutOfBounds { dim, index, len } => {
                write!(f, "index {index} out of bounds on {dim} (len {len})")
            }
            Refusal::Extrapolation { dim, label } => {
                write!(
                    f,
                    "interpolation label {label} outside coordinate range on {dim}"
                )
            }
            Refusal::BadArgument(why) => write!(f, "bad argument: {why}"),
        }
    }
}

impl std::error::Error for Refusal {}

/// How [`DataArray::align`] reconciles differing coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    /// Keep only coordinates present in both arrays (per shared dim).
    Inner,
}

/// One named dimension with its coordinate labels.
#[derive(Debug, Clone, PartialEq)]
pub struct Dim {
    /// Dimension name (e.g. `"time"`, `"lat"`).
    pub name: String,
    /// Coordinate label per index along this dimension.
    pub coords: Vec<f64>,
}

/// An N-d array of `f64` with named, coordinated dimensions and string
/// attributes. Data is row-major in dimension declaration order.
#[derive(Debug, Clone, PartialEq)]
pub struct DataArray {
    name: String,
    dims: Vec<Dim>,
    data: Vec<f64>,
    attrs: Vec<(String, String)>,
}

fn strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

fn decompose(mut flat: usize, shape: &[usize], strides: &[usize], out: &mut [usize]) {
    for i in 0..shape.len() {
        out[i] = flat.checked_div(strides[i]).unwrap_or(0);
        flat -= out[i] * strides[i];
    }
}

impl DataArray {
    /// Construct from dimensions (name, coordinates) and row-major data.
    /// Refuses duplicate dimension names and shape mismatches. A scalar
    /// is `dims = vec![]` with one data element.
    pub fn new(
        name: &str,
        dims: Vec<(&str, Vec<f64>)>,
        data: Vec<f64>,
    ) -> Result<DataArray, Refusal> {
        let mut seen: Vec<&str> = Vec::new();
        for (d, _) in &dims {
            if seen.contains(d) {
                return Err(Refusal::DuplicateDim(d.to_string()));
            }
            seen.push(d);
        }
        let expected: usize = dims.iter().map(|(_, c)| c.len()).product();
        if expected != data.len() {
            return Err(Refusal::ShapeMismatch {
                expected,
                actual: data.len(),
            });
        }
        Ok(DataArray {
            name: name.to_string(),
            dims: dims
                .into_iter()
                .map(|(n, c)| Dim {
                    name: n.to_string(),
                    coords: c,
                })
                .collect(),
            data,
            attrs: Vec::new(),
        })
    }

    /// Array name.
    pub fn name(&self) -> &str {
        &self.name
    }
    /// Dimensions in declaration order.
    pub fn dims(&self) -> &[Dim] {
        &self.dims
    }
    /// Dimension names in declaration order.
    pub fn dim_names(&self) -> Vec<&str> {
        self.dims.iter().map(|d| d.name.as_str()).collect()
    }
    /// Shape (length per dimension).
    pub fn shape(&self) -> Vec<usize> {
        self.dims.iter().map(|d| d.coords.len()).collect()
    }
    /// Total element count.
    pub fn size(&self) -> usize {
        self.data.len()
    }
    /// Row-major data.
    pub fn data(&self) -> &[f64] {
        &self.data
    }
    /// Coordinates of a dimension, if present.
    pub fn coords(&self, dim: &str) -> Option<&[f64]> {
        self.dims
            .iter()
            .find(|d| d.name == dim)
            .map(|d| d.coords.as_slice())
    }
    /// Set an attribute (units, long_name, source…); replaces any existing
    /// value for the key. Attributes propagate through operations from
    /// the left operand.
    pub fn set_attr(&mut self, key: &str, value: &str) {
        if let Some(slot) = self.attrs.iter_mut().find(|(k, _)| k == key) {
            slot.1 = value.to_string();
        } else {
            self.attrs.push((key.to_string(), value.to_string()));
        }
    }
    /// Attribute value by key.
    pub fn attr(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn dim_index(&self, dim: &str) -> Result<usize, Refusal> {
        self.dims
            .iter()
            .position(|d| d.name == dim)
            .ok_or_else(|| Refusal::UnknownDim(dim.to_string()))
    }

    /// Element at multi-index (one index per dimension, declaration
    /// order). `None` if rank or bounds disagree.
    pub fn get(&self, index: &[usize]) -> Option<f64> {
        if index.len() != self.dims.len() {
            return None;
        }
        let shape = self.shape();
        if index.iter().zip(&shape).any(|(i, s)| i >= s) {
            return None;
        }
        let st = strides(&shape);
        let flat: usize = index.iter().zip(&st).map(|(i, s)| i * s).sum();
        Some(self.data[flat])
    }

    fn take_indices(&self, axis: usize, keep: &[usize]) -> DataArray {
        let shape = self.shape();
        let st = strides(&shape);
        let mut new_shape = shape.clone();
        new_shape[axis] = keep.len();
        let new_size: usize = new_shape.iter().product();
        let new_st = strides(&new_shape);
        let mut data = vec![0.0f64; new_size];
        let mut idx = vec![0usize; shape.len()];
        for flat in 0..new_size {
            decompose(flat, &new_shape, &new_st, &mut idx);
            let mut src = idx.clone();
            src[axis] = keep[idx[axis]];
            let src_flat: usize = src.iter().zip(&st).map(|(i, s)| i * s).sum();
            data[flat] = self.data[src_flat];
        }
        let mut dims = self.dims.clone();
        dims[axis].coords = keep.iter().map(|&i| self.dims[axis].coords[i]).collect();
        DataArray {
            name: self.name.clone(),
            dims,
            data,
            attrs: self.attrs.clone(),
        }
    }

    fn drop_axis(&self, axis: usize, at: usize) -> DataArray {
        let taken = self.take_indices(axis, &[at]);
        let mut dims = taken.dims;
        dims.remove(axis);
        DataArray {
            name: taken.name,
            dims,
            data: taken.data,
            attrs: taken.attrs,
        }
    }

    /// Select exact label on a dimension, dropping that dimension.
    /// Refuses [`Refusal::LabelNotFound`] — use [`DataArray::sel_nearest`]
    /// when approximate matching is what you mean.
    pub fn sel(&self, dim: &str, label: f64) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let at = self.dims[axis]
            .coords
            .iter()
            .position(|c| *c == label)
            .ok_or_else(|| Refusal::LabelNotFound {
                dim: dim.to_string(),
                label,
            })?;
        Ok(self.drop_axis(axis, at))
    }

    /// Select nearest label on a dimension (ties take the lower index),
    /// dropping that dimension.
    pub fn sel_nearest(&self, dim: &str, label: f64) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        if self.dims[axis].coords.is_empty() {
            return Err(Refusal::EmptySelection {
                dim: dim.to_string(),
            });
        }
        let at = self.dims[axis]
            .coords
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                (*a - label)
                    .abs()
                    .partial_cmp(&(*b - label).abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(i, _)| i)
            .unwrap_or(0);
        Ok(self.drop_axis(axis, at))
    }

    /// Select by integer index, dropping the dimension.
    pub fn isel(&self, dim: &str, index: usize) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let len = self.dims[axis].coords.len();
        if index >= len {
            return Err(Refusal::IndexOutOfBounds {
                dim: dim.to_string(),
                index,
                len,
            });
        }
        Ok(self.drop_axis(axis, index))
    }

    /// Inclusive label slice `lo <= coord <= hi`; requires strictly
    /// increasing coordinates. Refuses an empty result.
    pub fn slice(&self, dim: &str, lo: f64, hi: f64) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let coords = &self.dims[axis].coords;
        if coords.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Refusal::NonMonotonicCoord {
                dim: dim.to_string(),
            });
        }
        let keep: Vec<usize> = coords
            .iter()
            .enumerate()
            .filter(|(_, c)| **c >= lo && **c <= hi)
            .map(|(i, _)| i)
            .collect();
        if keep.is_empty() {
            return Err(Refusal::EmptySelection {
                dim: dim.to_string(),
            });
        }
        Ok(self.take_indices(axis, &keep))
    }

    /// Rename a dimension (coordinates unchanged).
    pub fn rename_dim(&self, from: &str, to: &str) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(from)?;
        if from != to && self.dims.iter().any(|d| d.name == to) {
            return Err(Refusal::DuplicateDim(to.to_string()));
        }
        let mut out = self.clone();
        out.dims[axis].name = to.to_string();
        Ok(out)
    }

    /// Transpose to the given dimension order (a permutation of the
    /// current dimensions).
    pub fn transpose(&self, order: &[&str]) -> Result<DataArray, Refusal> {
        if order.len() != self.dims.len() {
            return Err(Refusal::BadArgument(format!(
                "transpose order has {} dims, array has {}",
                order.len(),
                self.dims.len()
            )));
        }
        let axes: Vec<usize> = order
            .iter()
            .map(|d| self.dim_index(d))
            .collect::<Result<_, _>>()?;
        let shape = self.shape();
        let st = strides(&shape);
        let new_shape: Vec<usize> = axes.iter().map(|&a| shape[a]).collect();
        let new_st = strides(&new_shape);
        let mut data = vec![0.0f64; self.data.len()];
        let mut idx = vec![0usize; shape.len()];
        for flat in 0..data.len() {
            decompose(flat, &new_shape, &new_st, &mut idx);
            let mut src = vec![0usize; shape.len()];
            for (new_axis, &old_axis) in axes.iter().enumerate() {
                src[old_axis] = idx[new_axis];
            }
            let src_flat: usize = src.iter().zip(&st).map(|(i, s)| i * s).sum();
            data[flat] = self.data[src_flat];
        }
        Ok(DataArray {
            name: self.name.clone(),
            dims: axes.iter().map(|&a| self.dims[a].clone()).collect(),
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Elementwise map, preserving labels and attributes.
    pub fn map(&self, f: impl Fn(f64) -> f64) -> DataArray {
        let mut out = self.clone();
        out.data = self.data.iter().map(|v| f(*v)).collect();
        out
    }

    /// Replace values failing `keep` with `fill` (e.g. mask negatives).
    pub fn where_mask(&self, keep: impl Fn(f64) -> bool, fill: f64) -> DataArray {
        self.map(|v| if keep(v) { v } else { fill })
    }

    fn reduce_dim(&self, dim: &str, f: impl Fn(&[f64]) -> f64) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let shape = self.shape();
        let st = strides(&shape);
        let n = shape[axis];
        let mut new_shape = shape.clone();
        new_shape.remove(axis);
        let new_size: usize = new_shape.iter().product::<usize>().max(1);
        let new_st = strides(&new_shape);
        let mut data = vec![0.0f64; new_size];
        let mut idx = vec![0usize; new_shape.len()];
        let mut column = vec![0.0f64; n];
        for flat in 0..new_size {
            decompose(flat, &new_shape, &new_st, &mut idx);
            for k in 0..n {
                let mut src = Vec::with_capacity(shape.len());
                let mut j = 0;
                for a in 0..shape.len() {
                    if a == axis {
                        src.push(k);
                    } else {
                        src.push(idx[j]);
                        j += 1;
                    }
                }
                let src_flat: usize = src.iter().zip(&st).map(|(i, s)| i * s).sum();
                column[k] = self.data[src_flat];
            }
            data[flat] = f(&column);
        }
        let mut dims = self.dims.clone();
        dims.remove(axis);
        Ok(DataArray {
            name: self.name.clone(),
            dims,
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Mean over a dimension (NaN propagates; see `mean_dim_skipna`).
    pub fn mean_dim(&self, dim: &str) -> Result<DataArray, Refusal> {
        self.reduce_dim(dim, |c| c.iter().sum::<f64>() / c.len() as f64)
    }
    /// Mean over a dimension ignoring NaNs (all-NaN slice gives NaN).
    pub fn mean_dim_skipna(&self, dim: &str) -> Result<DataArray, Refusal> {
        self.reduce_dim(dim, |c| {
            let (sum, count) = c
                .iter()
                .filter(|v| !v.is_nan())
                .fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
            if count == 0 {
                f64::NAN
            } else {
                sum / count as f64
            }
        })
    }
    /// Sum over a dimension.
    pub fn sum_dim(&self, dim: &str) -> Result<DataArray, Refusal> {
        self.reduce_dim(dim, |c| c.iter().sum())
    }
    /// Minimum over a dimension.
    pub fn min_dim(&self, dim: &str) -> Result<DataArray, Refusal> {
        self.reduce_dim(dim, |c| c.iter().copied().fold(f64::INFINITY, f64::min))
    }
    /// Maximum over a dimension.
    pub fn max_dim(&self, dim: &str) -> Result<DataArray, Refusal> {
        self.reduce_dim(dim, |c| c.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    }
    /// Population standard deviation over a dimension.
    pub fn std_dim(&self, dim: &str) -> Result<DataArray, Refusal> {
        self.reduce_dim(dim, |c| {
            let mean = c.iter().sum::<f64>() / c.len() as f64;
            (c.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / c.len() as f64).sqrt()
        })
    }
    /// Mean of all elements.
    pub fn mean(&self) -> f64 {
        self.data.iter().sum::<f64>() / self.data.len() as f64
    }
    /// Sum of all elements.
    pub fn sum(&self) -> f64 {
        self.data.iter().sum()
    }

    /// First difference along a dimension (length shrinks by one;
    /// coordinates become the right endpoints).
    pub fn diff(&self, dim: &str) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let n = self.dims[axis].coords.len();
        if n < 2 {
            return Err(Refusal::BadArgument(format!(
                "diff on {dim} needs >= 2 points"
            )));
        }
        let hi = self.take_indices(axis, &(1..n).collect::<Vec<_>>());
        let lo = self.take_indices(axis, &(0..n - 1).collect::<Vec<_>>());
        // Same coords length but shifted labels: subtract positionally by
        // constructing manually (alignment would refuse shifted coords,
        // which is correct for user arithmetic but not for diff).
        let data: Vec<f64> = hi.data.iter().zip(&lo.data).map(|(a, b)| a - b).collect();
        Ok(DataArray {
            name: self.name.clone(),
            dims: hi.dims,
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Cumulative sum along a dimension.
    pub fn cumsum(&self, dim: &str) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let shape = self.shape();
        let st = strides(&shape);
        let mut data = self.data.clone();
        let mut idx = vec![0usize; shape.len()];
        for flat in 0..data.len() {
            decompose(flat, &shape, &st, &mut idx);
            if idx[axis] > 0 {
                data[flat] += data[flat - st[axis]];
            }
        }
        Ok(DataArray {
            name: self.name.clone(),
            dims: self.dims.clone(),
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Centered rolling mean along a dimension; window must be odd.
    /// Edges use the available partial window (documented, Xarray's
    /// `min_periods=1` behaviour).
    pub fn rolling_mean(&self, dim: &str, window: usize) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        if window == 0 || window % 2 == 0 {
            return Err(Refusal::BadArgument(format!(
                "rolling window must be odd and positive, got {window}"
            )));
        }
        let half = window / 2;
        let n = self.dims[axis].coords.len();
        let shape = self.shape();
        let st = strides(&shape);
        let mut data = vec![0.0f64; self.data.len()];
        let mut idx = vec![0usize; shape.len()];
        for flat in 0..data.len() {
            decompose(flat, &shape, &st, &mut idx);
            let center = idx[axis] as isize;
            let (mut sum, mut count) = (0.0f64, 0usize);
            for k in (center - half as isize)..=(center + half as isize) {
                if k >= 0 && (k as usize) < n {
                    let src_flat = flat as isize + (k - center) * st[axis] as isize;
                    sum += self.data[src_flat as usize];
                    count += 1;
                }
            }
            data[flat] = sum / count as f64;
        }
        Ok(DataArray {
            name: self.name.clone(),
            dims: self.dims.clone(),
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Group-by mean: `groups[i]` is the group label of coordinate `i`
    /// along `dim` (e.g. month number per timestamp). Result replaces
    /// `dim` with a dimension of the same name whose coordinates are the
    /// sorted unique group labels. This is Xarray's `groupby(...).mean()`
    /// with the grouping made explicit.
    pub fn groupby_mean(&self, dim: &str, groups: &[f64]) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let n = self.dims[axis].coords.len();
        if groups.len() != n {
            return Err(Refusal::BadArgument(format!(
                "groupby on {dim}: {} group labels for {n} coordinates",
                groups.len()
            )));
        }
        let mut labels: Vec<f64> = groups.to_vec();
        labels.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        labels.dedup();
        if labels.is_empty() {
            return Err(Refusal::EmptySelection {
                dim: dim.to_string(),
            });
        }
        // Result dims: original dims with `dim` coords replaced by labels.
        let mut dims = self.dims.clone();
        dims[axis].coords = labels.clone();
        let shape: Vec<usize> = dims.iter().map(|d| d.coords.len()).collect();
        let st = strides(&shape);
        let mut reduced_shape = shape.clone();
        reduced_shape.remove(axis);
        let reduced_st = strides(&reduced_shape);
        let mut data = vec![0.0f64; shape.iter().product()];
        let mut idx = vec![0usize; shape.len()];
        for (gi, &label) in labels.iter().enumerate() {
            let keep: Vec<usize> = groups
                .iter()
                .enumerate()
                .filter(|(_, g)| **g == label)
                .map(|(i, _)| i)
                .collect();
            let part = self.take_indices(axis, &keep).mean_dim(dim)?;
            for flat in 0..data.len() {
                decompose(flat, &shape, &st, &mut idx);
                if idx[axis] == gi {
                    let mut src = idx.clone();
                    src.remove(axis);
                    let src_flat: usize = src.iter().zip(&reduced_st).map(|(i, s)| i * s).sum();
                    data[flat] = part.data[src_flat];
                }
            }
        }
        Ok(DataArray {
            name: self.name.clone(),
            dims,
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Linear interpolation along a dimension to new labels. Coordinates
    /// must be strictly increasing; labels outside the range are refused
    /// ([`Refusal::Extrapolation`]), never clamped silently.
    pub fn interp(&self, dim: &str, labels: &[f64]) -> Result<DataArray, Refusal> {
        let axis = self.dim_index(dim)?;
        let coords = self.dims[axis].coords.clone();
        if coords.len() < 2 || coords.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Refusal::NonMonotonicCoord {
                dim: dim.to_string(),
            });
        }
        for &label in labels {
            if label < coords[0] || label > coords[coords.len() - 1] {
                return Err(Refusal::Extrapolation {
                    dim: dim.to_string(),
                    label,
                });
            }
        }
        let shape = self.shape();
        let st = strides(&shape);
        let mut new_shape = shape.clone();
        new_shape[axis] = labels.len();
        let new_st = strides(&new_shape);
        let mut data = vec![0.0f64; new_shape.iter().product()];
        let mut idx = vec![0usize; shape.len()];
        for flat in 0..data.len() {
            decompose(flat, &new_shape, &new_st, &mut idx);
            let label = labels[idx[axis]];
            let upper = coords
                .iter()
                .position(|c| *c >= label)
                .unwrap_or(coords.len() - 1);
            let (lo_i, hi_i, frac) = if upper == 0 {
                (0, 0, 0.0)
            } else {
                let (x0, x1) = (coords[upper - 1], coords[upper]);
                (upper - 1, upper, (label - x0) / (x1 - x0))
            };
            let mut src_lo = idx.clone();
            src_lo[axis] = lo_i;
            let mut src_hi = idx.clone();
            src_hi[axis] = hi_i;
            let f_lo: usize = src_lo.iter().zip(&st).map(|(i, s)| i * s).sum();
            let f_hi: usize = src_hi.iter().zip(&st).map(|(i, s)| i * s).sum();
            data[flat] = self.data[f_lo] * (1.0 - frac) + self.data[f_hi] * frac;
        }
        let mut dims = self.dims.clone();
        dims[axis].coords = labels.to_vec();
        Ok(DataArray {
            name: self.name.clone(),
            dims,
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Align two arrays on shared dimensions. [`Join::Inner`] keeps only
    /// coordinates present in both; dimensions unique to one array pass
    /// through. Refuses if a shared dimension's intersection is empty.
    pub fn align(&self, other: &DataArray, join: Join) -> Result<(DataArray, DataArray), Refusal> {
        let Join::Inner = join;
        let mut a = self.clone();
        let mut b = other.clone();
        for dim in self.dims.clone() {
            if let Some(other_coords) = other.coords(&dim.name) {
                let common: Vec<f64> = dim
                    .coords
                    .iter()
                    .copied()
                    .filter(|c| other_coords.contains(c))
                    .collect();
                if common.is_empty() {
                    return Err(Refusal::EmptySelection {
                        dim: dim.name.clone(),
                    });
                }
                let keep_a: Vec<usize> = dim
                    .coords
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| common.contains(c))
                    .map(|(i, _)| i)
                    .collect();
                let keep_b: Vec<usize> = other_coords
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| common.contains(c))
                    .map(|(i, _)| i)
                    .collect();
                a = a.take_indices(a.dim_index(&dim.name)?, &keep_a);
                b = b.take_indices(b.dim_index(&dim.name)?, &keep_b);
            }
        }
        Ok((a, b))
    }

    fn binary(&self, other: &DataArray, f: impl Fn(f64, f64) -> f64) -> Result<DataArray, Refusal> {
        // Result dims: self's order, then other's extra dims.
        let mut dims = self.dims.clone();
        for d in &other.dims {
            match dims.iter().find(|x| x.name == d.name) {
                Some(existing) => {
                    if existing.coords != d.coords {
                        return Err(Refusal::CoordMismatch {
                            dim: d.name.clone(),
                        });
                    }
                }
                None => dims.push(d.clone()),
            }
        }
        let shape: Vec<usize> = dims.iter().map(|d| d.coords.len()).collect();
        let st = strides(&shape);
        let self_shape = self.shape();
        let self_st = strides(&self_shape);
        let other_shape = other.shape();
        let other_st = strides(&other_shape);
        let self_axes: Vec<Option<usize>> = dims
            .iter()
            .map(|d| self.dims.iter().position(|x| x.name == d.name))
            .collect();
        let other_axes: Vec<Option<usize>> = dims
            .iter()
            .map(|d| other.dims.iter().position(|x| x.name == d.name))
            .collect();
        let mut data = vec![0.0f64; shape.iter().product()];
        let mut idx = vec![0usize; shape.len()];
        for flat in 0..data.len() {
            decompose(flat, &shape, &st, &mut idx);
            let mut self_flat = 0usize;
            let mut other_flat = 0usize;
            for a in 0..shape.len() {
                if let Some(sa) = self_axes[a] {
                    self_flat += idx[a] * self_st[sa];
                }
                if let Some(oa) = other_axes[a] {
                    other_flat += idx[a] * other_st[oa];
                }
            }
            data[flat] = f(self.data[self_flat], other.data[other_flat]);
        }
        Ok(DataArray {
            name: self.name.clone(),
            dims,
            data,
            attrs: self.attrs.clone(),
        })
    }

    /// Elementwise addition with label alignment and broadcasting.
    /// Shared dimensions must have identical coordinates
    /// ([`Refusal::CoordMismatch`] otherwise); dimensions present in only
    /// one operand broadcast.
    pub fn add(&self, other: &DataArray) -> Result<DataArray, Refusal> {
        self.binary(other, |a, b| a + b)
    }
    /// Elementwise subtraction with label alignment and broadcasting.
    pub fn sub(&self, other: &DataArray) -> Result<DataArray, Refusal> {
        self.binary(other, |a, b| a - b)
    }
    /// Elementwise multiplication with label alignment and broadcasting.
    pub fn mul(&self, other: &DataArray) -> Result<DataArray, Refusal> {
        self.binary(other, |a, b| a * b)
    }
    /// Elementwise division with label alignment and broadcasting.
    pub fn div(&self, other: &DataArray) -> Result<DataArray, Refusal> {
        self.binary(other, |a, b| a / b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field() -> DataArray {
        // time x lat, values chosen so means are hand-checkable.
        DataArray::new(
            "sst",
            vec![("time", vec![0.0, 1.0, 2.0]), ("lat", vec![57.0, 58.0])],
            vec![10.0, 8.0, 12.0, 9.0, 14.0, 10.0],
        )
        .unwrap()
    }

    #[test]
    fn broadcast_subtract_climatology() {
        let clim =
            DataArray::new("clim", vec![("lat", vec![57.0, 58.0])], vec![12.0, 9.0]).unwrap();
        let anomaly = field().sub(&clim).unwrap();
        assert_eq!(anomaly.dim_names(), vec!["time", "lat"]);
        assert_eq!(anomaly.data(), &[-2.0, -1.0, 0.0, 0.0, 2.0, 1.0]);
        // Dimension order of the other operand does not matter.
        let clim_t = clim.transpose(&["lat"]).unwrap();
        assert_eq!(field().sub(&clim_t).unwrap().data(), anomaly.data());
    }

    #[test]
    fn coord_mismatch_refused_then_aligned() {
        let shifted = DataArray::new("x", vec![("lat", vec![58.0, 59.0])], vec![1.0, 2.0]).unwrap();
        assert!(matches!(
            field().add(&shifted),
            Err(Refusal::CoordMismatch { ref dim }) if dim == "lat"
        ));
        let (a, b) = field().align(&shifted, Join::Inner).unwrap();
        assert_eq!(a.coords("lat"), Some(&[58.0][..]));
        let sum = a.add(&b).unwrap();
        assert_eq!(sum.data(), &[9.0, 10.0, 11.0]);
    }

    #[test]
    fn selection_and_slice() {
        let f = field();
        assert_eq!(f.sel("lat", 58.0).unwrap().data(), &[8.0, 9.0, 10.0]);
        assert!(matches!(
            f.sel("lat", 57.5),
            Err(Refusal::LabelNotFound { .. })
        ));
        assert_eq!(
            f.sel_nearest("lat", 57.6).unwrap().data(),
            &[8.0, 9.0, 10.0]
        );
        assert_eq!(f.isel("time", 2).unwrap().data(), &[14.0, 10.0]);
        assert!(matches!(
            f.isel("time", 3),
            Err(Refusal::IndexOutOfBounds { .. })
        ));
        let sliced = f.slice("time", 1.0, 2.0).unwrap();
        assert_eq!(sliced.shape(), vec![2, 2]);
        assert!(matches!(
            f.slice("time", 5.0, 6.0),
            Err(Refusal::EmptySelection { .. })
        ));
        assert!(matches!(f.sel("depth", 0.0), Err(Refusal::UnknownDim(_))));
    }

    #[test]
    fn reductions() {
        let f = field();
        assert_eq!(f.mean_dim("time").unwrap().data(), &[12.0, 9.0]);
        assert_eq!(f.sum_dim("lat").unwrap().data(), &[18.0, 21.0, 24.0]);
        assert_eq!(f.min_dim("time").unwrap().data(), &[10.0, 8.0]);
        assert_eq!(f.max_dim("time").unwrap().data(), &[14.0, 10.0]);
        assert_eq!(f.mean(), 10.5);
        let with_nan =
            DataArray::new("x", vec![("t", vec![0.0, 1.0])], vec![1.0, f64::NAN]).unwrap();
        assert!(with_nan.mean_dim("t").unwrap().data()[0].is_nan());
        assert_eq!(with_nan.mean_dim_skipna("t").unwrap().data(), &[1.0]);
    }

    #[test]
    fn transpose_roundtrip_and_rename() {
        let f = field();
        let t = f.transpose(&["lat", "time"]).unwrap();
        assert_eq!(t.shape(), vec![2, 3]);
        assert_eq!(t.data(), &[10.0, 12.0, 14.0, 8.0, 9.0, 10.0]);
        assert_eq!(t.transpose(&["time", "lat"]).unwrap().data(), f.data());
        let r = f.rename_dim("lat", "latitude").unwrap();
        assert_eq!(r.dim_names(), vec!["time", "latitude"]);
        assert!(matches!(
            f.rename_dim("lat", "time"),
            Err(Refusal::DuplicateDim(_))
        ));
    }

    #[test]
    fn diff_cumsum_rolling_groupby() {
        let x = DataArray::new(
            "x",
            vec![("t", vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])],
            vec![1.0, 3.0, 6.0, 10.0, 15.0, 21.0],
        )
        .unwrap();
        assert_eq!(x.diff("t").unwrap().data(), &[2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            x.diff("t").unwrap().coords("t"),
            Some(&[1.0, 2.0, 3.0, 4.0, 5.0][..])
        );
        assert_eq!(
            x.cumsum("t").unwrap().data(),
            &[1.0, 4.0, 10.0, 20.0, 35.0, 56.0]
        );
        // Centered window 3, partial edges: [ (1+3)/2, (1+3+6)/3, ... ]
        let r = x.rolling_mean("t", 3).unwrap();
        assert_eq!(r.data()[0], 2.0);
        assert!((r.data()[1] - 10.0 / 3.0).abs() < 1e-12);
        assert!(matches!(
            x.rolling_mean("t", 4),
            Err(Refusal::BadArgument(_))
        ));
        // Months: t=0,1 in month 1; 2,3 in month 2; 4,5 in month 1 again
        // (two years) — groupby collects non-contiguous members.
        let g = x
            .groupby_mean("t", &[1.0, 1.0, 2.0, 2.0, 1.0, 1.0])
            .unwrap();
        assert_eq!(g.coords("t"), Some(&[1.0, 2.0][..]));
        assert_eq!(g.data(), &[(1.0 + 3.0 + 15.0 + 21.0) / 4.0, 8.0]);
    }

    #[test]
    fn interp_linear_and_extrapolation_refused() {
        let x = DataArray::new("x", vec![("t", vec![0.0, 2.0])], vec![0.0, 4.0]).unwrap();
        let y = x.interp("t", &[0.5, 1.0, 1.5]).unwrap();
        assert_eq!(y.data(), &[1.0, 2.0, 3.0]);
        assert!(matches!(
            x.interp("t", &[3.0]),
            Err(Refusal::Extrapolation { .. })
        ));
        // sin sampled coarsely, interpolated midpoint vs analytic bound:
        // linear interp error <= h^2/8 * max|f''| = (pi/2)^2/8 ~ 0.31.
        let s = DataArray::new(
            "s",
            vec![(
                "t",
                vec![0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI],
            )],
            vec![0.0, 1.0, 0.0],
        )
        .unwrap();
        let mid = s.interp("t", &[std::f64::consts::FRAC_PI_4]).unwrap();
        assert!((mid.data()[0] - 0.5).abs() < 1e-12);
        assert!((mid.data()[0] - std::f64::consts::FRAC_PI_4.sin()).abs() < 0.31);
    }

    #[test]
    fn constructor_refusals() {
        assert!(matches!(
            DataArray::new("x", vec![("t", vec![0.0, 1.0])], vec![1.0]),
            Err(Refusal::ShapeMismatch {
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            DataArray::new("x", vec![("t", vec![0.0]), ("t", vec![1.0])], vec![1.0]),
            Err(Refusal::DuplicateDim(_))
        ));
        let scalar = DataArray::new("s", vec![], vec![42.0]).unwrap();
        assert_eq!(scalar.size(), 1);
        assert_eq!(
            field().add(&scalar).unwrap().data(),
            &[52.0, 50.0, 54.0, 51.0, 56.0, 52.0]
        );
    }
}
