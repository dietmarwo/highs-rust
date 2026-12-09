//! Debug helper: read one MPS file with the port or the reference and print
//! the return code and the log. Usage: mps_one <path> <mode> <dev> <rust|cpp>
use highs_oracle::ffi4::{self as o, take};
use highs_rust::io::filereader_mps::read_model_from_file;
use highs_rust::lp_data::hconst::HighsLogType;
use highs_rust::lp_data::highs_options::HighsOptions;
use highs_rust::model::highs_model::HighsModel;
use std::ffi::CString;
use std::rc::Rc;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, mode, dev): (&str, i32, i32) = (&a[1], a[2].parse().unwrap(), a[3].parse().unwrap());
    if a[4] == "cpp" {
        let c = CString::new(path).unwrap();
        let (mut d, mut dl, mut l, mut ll) = (std::ptr::null_mut(), 0usize, std::ptr::null_mut(), 0usize);
        let rc = unsafe { o::oracle_mps_read(c.as_ptr(), mode, dev, &mut d, &mut dl, &mut l, &mut ll) };
        let _ = take(d, dl);
        println!("rc {rc}\n{}", String::from_utf8_lossy(&take(l, ll)).replace('\x1f', "\n"));
    } else {
        let mut opt = HighsOptions::new();
        opt.output_flag.set(dev >= 0);
        opt.log_to_console.set(false);
        opt.log_dev_level.set(dev.max(0) as _);
        opt.mps_parser_type_free = mode == 1;
        if mode >= 2 {
            opt.keep_n_rows = (mode - 3) as _;
        }
        opt.log_options.user_log_callback = Some(Rc::new(|t: HighsLogType, m: &[u8]| {
            print!("{}|{}", t as i32, String::from_utf8_lossy(m))
        }));
        let mut model = HighsModel::new();
        let rc = read_model_from_file(&opt, path.as_bytes(), &mut model);
        println!("rc {rc:?}");
    }
}
