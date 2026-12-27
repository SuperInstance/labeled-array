use labeled_array::DataArray;

fn main() {
    let field = DataArray::new(
        "sst",
        vec![("time", vec![0.0, 1.0]), ("lat", vec![57.0, 58.0])],
        vec![10.0, 8.0, 12.0, 9.0],
    )
    .unwrap();
    let clim = DataArray::new("clim", vec![("lat", vec![57.0, 58.0])], vec![10.0, 8.5]).unwrap();
    let anomaly = field.sub(&clim).unwrap();
    assert_eq!(anomaly.data(), &[0.0, -0.5, 2.0, 0.5]);
    println!("anomaly: {:?}", anomaly.data());
}
