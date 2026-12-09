//! Writes the option records of the C++ reference to a TSV file, the input
//! of tools/gen_options.py. Usage: cargo run -p highs-oracle --example
//! dump_options -- <path>
fn main() {
    let path = std::env::args().nth(1).expect("output path");
    let c = std::ffi::CString::new(path.clone()).unwrap();
    let n = unsafe { highs_oracle::ffi3::oracle_options_dump(c.as_ptr()) };
    assert!(n > 0, "dump failed");
    eprintln!("{n} option records written to {path}");
}
