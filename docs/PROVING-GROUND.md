# labeled-array — proving ground

Measured 2026-12-27, `cargo run --release --example proving_ground`
(CARGO_BUILD_JOBS=2). Workload per grid: climatology (`mean_dim`),
anomaly (broadcast subtract), monthly `groupby_mean`; checksum is the
sum of squared monthly-anomaly values. Checksums deterministic across
devices; wall times single-run.

## ProArt (x86_64, WSL2)

```
grid 30x20x20 checksum=0.000000000 anomaly_mean=5.773e-15 wall=0.001s
grid 90x40x40 checksum=331.152664885 anomaly_mean=-2.740e-15 wall=0.011s
grid 180x60x60 checksum=2739.853446059 anomaly_mean=-5.629e-14 wall=0.028s
align_identical checksum=0.000000000 wall=0.000s
```

## Thor (aarch64, Jetson AGX Thor)

```
grid 30x20x20 checksum=0.000000000 anomaly_mean=5.773e-15 wall=0.002s
grid 90x40x40 checksum=331.152664885 anomaly_mean=-2.740e-15 wall=0.026s
grid 180x60x60 checksum=2739.853446059 anomaly_mean=-5.629e-14 wall=0.076s
align_identical checksum=0.000000000 wall=0.001s
```

## Reading the numbers

- Checksums and anomaly means identical on both devices. The 30-step
  grid has a single 30-day group, so its monthly anomaly is ~0 by
  construction; the larger grids exercise real grouping.
- Anomaly mean is ~1e-14: broadcast subtraction of the climatology is
  exact to floating-point rounding, as it must be.
- 648k-element grid pipeline in 28 ms (ProArt) / 76 ms (Thor). Honest
  note: operations allocate fresh arrays (no views, no chunking); this
  is an in-memory core, not a lazy/chunked engine.
