//! Proving ground: deterministic checksums + single-run wall times.
//! `cargo run --release --example proving_ground`
use labeled_array::{DataArray, Join};
use std::time::Instant;

fn grid(nt: usize, nlat: usize, nlon: usize) -> DataArray {
    let time: Vec<f64> = (0..nt).map(|i| i as f64).collect();
    let lat: Vec<f64> = (0..nlat).map(|i| 50.0 + i as f64 * 0.25).collect();
    let lon: Vec<f64> = (0..nlon).map(|i| -140.0 + i as f64 * 0.25).collect();
    let mut data = Vec::with_capacity(nt * nlat * nlon);
    for t in 0..nt {
        for la in 0..nlat {
            for lo in 0..nlon {
                data.push(
                    ((t * 31 + la * 17 + lo * 7) % 1000) as f64 / 100.0 + (t as f64 * 0.01).sin(),
                );
            }
        }
    }
    DataArray::new(
        "field",
        vec![("time", time), ("lat", lat), ("lon", lon)],
        data,
    )
    .unwrap()
}

fn main() {
    for (nt, nlat, nlon) in [(30usize, 20usize, 20usize), (90, 40, 40), (180, 60, 60)] {
        let t0 = Instant::now();
        let field = grid(nt, nlat, nlon);
        let clim = field.mean_dim("time").unwrap();
        let anomaly = field.sub(&clim).unwrap();
        let monthly = anomaly
            .groupby_mean(
                "time",
                &(0..nt).map(|t| (t / 30) as f64).collect::<Vec<_>>(),
            )
            .unwrap();
        let checksum: f64 = monthly.data().iter().map(|v| v * v).sum::<f64>();
        println!(
            "grid {nt}x{nlat}x{nlon} checksum={checksum:.9} anomaly_mean={:.3e} wall={:.3}s",
            anomaly.mean(),
            t0.elapsed().as_secs_f64()
        );
    }
    // Alignment: two grids offset by one latitude step, inner join.
    let a = grid(10, 20, 20);
    let mut b = grid(10, 20, 20);
    b = b
        .rename_dim("lat", "lat2")
        .unwrap()
        .rename_dim("lat2", "lat")
        .unwrap();
    let t0 = Instant::now();
    let (aa, bb) = a.align(&b, Join::Inner).unwrap();
    let diff = aa.sub(&bb).unwrap();
    println!(
        "align_identical checksum={:.9} wall={:.3}s",
        diff.data().iter().sum::<f64>(),
        t0.elapsed().as_secs_f64()
    );
}
