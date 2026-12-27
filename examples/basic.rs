//! Sitka-flavoured example: SST field (time, lat, lon), climatology
//! anomaly, monthly groupby, nearest-point time series.
use labeled_array::DataArray;

fn main() {
    // 12 months x 2 lat x 2 lon, deterministic synthetic SST.
    let months: Vec<f64> = (1..=12).map(|m| m as f64).collect();
    let mut data = Vec::new();
    for &m in &months {
        for (li, lat) in [57.0, 58.0].iter().enumerate() {
            for (lo_i, _lon) in [-135.0, -134.0].iter().enumerate() {
                let seasonal = 4.0 * ((m - 1.0) / 12.0 * std::f64::consts::TAU).sin();
                data.push(9.0 + seasonal - (lat - 57.0) + 0.1 * lo_i as f64 + 0.01 * li as f64);
            }
        }
    }
    let mut sst = DataArray::new(
        "sst",
        vec![
            ("month", months),
            ("lat", vec![57.0, 58.0]),
            ("lon", vec![-135.0, -134.0]),
        ],
        data,
    )
    .unwrap();
    sst.set_attr("units", "degC");
    let clim = sst.mean_dim("month").unwrap();
    let anomaly = sst.sub(&clim).unwrap();
    println!("anomaly mean (should be ~0): {:.3e}", anomaly.mean());
    println!(
        "climatology at 57N: {:?}",
        clim.sel("lat", 57.0).unwrap().data()
    );
    let winter = sst.slice("month", 12.0, 12.0).unwrap().mean();
    let summer = sst.slice("month", 6.0, 8.0).unwrap().mean();
    println!("Dec mean {winter:.2} C, Jun-Aug mean {summer:.2} C");
    let point = sst
        .sel_nearest("lat", 57.1)
        .unwrap()
        .sel_nearest("lon", -134.9)
        .unwrap();
    println!("nearest-point monthly series: {:?}", point.data());
}
