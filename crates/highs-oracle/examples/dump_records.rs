//! Writes the reference's info and run-data record tables to
//! docs/inventory/{info,run_data}_<variant>.tsv, for tools/gen_records.py.
fn main() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/inventory");
    for (kind, name) in [(0, "info"), (1, "run_data")] {
        let p = dir.join(format!("{name}_{}.tsv", highs_oracle::VARIANT));
        std::fs::write(&p, highs_oracle::ffi5::records(kind)).unwrap();
        println!("wrote {}", p.display());
    }
}
