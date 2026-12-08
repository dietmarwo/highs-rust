//! Port of `FilereaderMps::readModelFromFile` (`highs/io/FilereaderMps.cpp`).
//!
//! Both branches are ported: the free-format reader (`HMpsFF`) and, when it
//! hands over (`kFixedFormat`) or `mps_parser_type_free` is false, the
//! fixed-format reader (`HMPSIO`'s `readMps`; see its module for the domain
//! on which it is defined).

use crate::cxx::printf::Arg;
use crate::io::filereader::FilereaderRetcode;
use crate::io::highs_io::highs_log_user;
use crate::io::hmps_ff::{FreeFormatParserReturnCode, HMpsFF};
use crate::io::hmpsio::read_mps;
use crate::lp_data::highs_model_utils::has_names_with_spaces;
use crate::lp_data::hconst::{HighsLogType, K_HIGHS_INF};
use crate::lp_data::highs_options::HighsOptions;
use crate::model::highs_model::HighsModel;

/// `FilereaderMps::readModelFromFile(options, filename, model)`.
pub fn read_model_from_file(options: &HighsOptions, filename: &[u8], model: &mut HighsModel) -> FilereaderRetcode {
    if options.mps_parser_type_free {
        let mut parser = HMpsFF::new(&options.log_options);
        if options.time_limit < K_HIGHS_INF && options.time_limit > 0.0 {
            parser.time_limit_ = options.time_limit;
        }
        let result = parser.load_problem(filename, model);
        match result {
            FreeFormatParserReturnCode::Success => {
                model.lp_.ensure_colwise();
                debug_assert!(!model.lp_.objective_name_.is_empty());
                return if parser.warning_issued_ { FilereaderRetcode::Warning } else { FilereaderRetcode::Ok };
            }
            FreeFormatParserReturnCode::ParserError => return FilereaderRetcode::ParserError,
            FreeFormatParserReturnCode::FileNotFound => return FilereaderRetcode::FileNotFound,
            FreeFormatParserReturnCode::FixedFormat => {
                highs_log_user(
                    &options.log_options,
                    HighsLogType::Warning,
                    "Free format reader has detected row name with spaces: switching to fixed format parser\n",
                    &[] as &[Arg],
                );
            }
            FreeFormatParserReturnCode::Timeout => {
                highs_log_user(
                    &options.log_options,
                    HighsLogType::Warning,
                    "Free format reader reached time_limit while parsing the input file\n",
                    &[],
                );
                return FilereaderRetcode::Timeout;
            }
        }
    }
    let mut warning_issued = false;
    let mut return_code = read_mps(
        &options.log_options,
        filename,
        -1,
        -1,
        &mut model.lp_,
        &mut model.hessian_,
        &mut warning_issued,
        options.keep_n_rows,
    );
    if return_code == FilereaderRetcode::Ok {
        model.lp_.ensure_colwise();
    }
    has_names_with_spaces(&options.log_options, &model.lp_);
    warning_issued = options.mps_parser_type_free || warning_issued;
    if return_code == FilereaderRetcode::Ok && warning_issued {
        return_code = FilereaderRetcode::Warning;
    }
    return_code
}
