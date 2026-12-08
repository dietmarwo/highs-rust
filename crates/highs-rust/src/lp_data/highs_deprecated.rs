//! Port of `highs/lp_data/HighsDeprecated.cpp`: the deprecated `Highs`
//! methods, each a deprecation warning and a call of its replacement.
//! `getModelStatus(const bool)` is `get_model_status_scaled`.

use crate::highs::Highs;
use crate::io::highs_io::UserLogCallback;
use crate::lp_data::hconst::{HighsModelStatus, HighsOptionType};
use crate::lp_data::highs_info::HighsInfo;
use crate::lp_data::highs_options::HighsOptions;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::HighsInt;
use std::cell::Ref;

impl Highs {
    /// `setLogCallback(user_log_callback, user_log_callback_data)`: the
    /// closure carries the data.
    pub fn set_log_callback(&mut self, user_log_callback: Option<UserLogCallback>) -> HighsStatus {
        self.deprecation_message("setLogCallback", "setCallback");
        self.options_.borrow_mut().log_options.user_log_callback = user_log_callback;
        HighsStatus::Ok
    }

    /// `setHighsOptionValue(option, const bool value)`.
    pub fn set_highs_option_value_bool(&mut self, option: &str, value: bool) -> HighsStatus {
        self.deprecation_message("setHighsOptionValue", "setOptionValue");
        self.set_option_value_bool(option, value)
    }

    /// `setHighsOptionValue(option, const HighsInt value)` (and the `int`
    /// overload of 64-bit builds).
    pub fn set_highs_option_value_int(&mut self, option: &str, value: HighsInt) -> HighsStatus {
        self.deprecation_message("setHighsOptionValue", "setOptionValue");
        self.set_option_value_int(option, value)
    }

    /// `setHighsOptionValue(option, const double value)`.
    pub fn set_highs_option_value_double(&mut self, option: &str, value: f64) -> HighsStatus {
        self.deprecation_message("setHighsOptionValue", "setOptionValue");
        self.set_option_value_double(option, value)
    }

    /// `setHighsOptionValue(option, const std::string& value)` and the
    /// `const char*` overload.
    pub fn set_highs_option_value_string(&mut self, option: &str, value: &str) -> HighsStatus {
        self.deprecation_message("setHighsOptionValue", "setOptionValue");
        self.set_option_value_string(option, value)
    }

    /// `readHighsOptions(filename)`.
    pub fn read_highs_options(&mut self, filename: &str) -> HighsStatus {
        self.deprecation_message("readHighsOptions", "readOptions");
        self.read_options(filename)
    }

    /// `passHighsOptions(options)`.
    pub fn pass_highs_options(&mut self, options: &HighsOptions) -> HighsStatus {
        self.deprecation_message("passHighsOptions", "passOptions");
        self.pass_options(options)
    }

    /// `getHighsOptionValue(option, bool& value)`.
    pub fn get_highs_option_value_bool(&mut self, option: &str, value: &mut bool) -> HighsStatus {
        self.deprecation_message("getHighsOptionValue", "getOptionValue");
        self.get_option_value_bool(option, value)
    }

    /// `getHighsOptionValue(option, HighsInt& value)`.
    pub fn get_highs_option_value_int(&mut self, option: &str, value: &mut HighsInt) -> HighsStatus {
        self.deprecation_message("getHighsOptionValue", "getOptionValue");
        self.get_option_value_int(option, value)
    }

    /// `getHighsOptionValue(option, double& value)`.
    pub fn get_highs_option_value_double(&mut self, option: &str, value: &mut f64) -> HighsStatus {
        self.deprecation_message("getHighsOptionValue", "getOptionValue");
        self.get_option_value_double(option, value)
    }

    /// `getHighsOptionValue(option, std::string& value)`.
    pub fn get_highs_option_value_string(&mut self, option: &str, value: &mut String) -> HighsStatus {
        self.deprecation_message("getHighsOptionValue", "getOptionValue");
        self.get_option_value_string(option, value)
    }

    /// `getHighsOptionType(option, type)`.
    pub fn get_highs_option_type(&mut self, option: &str, type_: &mut HighsOptionType) -> HighsStatus {
        self.deprecation_message("getHighsOptionType", "getOptionType");
        self.get_option_type(option, Some(type_))
    }

    /// `getHighsOptions()`.
    pub fn get_highs_options(&self) -> Ref<'_, HighsOptions> {
        self.deprecation_message("getHighsOptions", "getOptions");
        self.get_options()
    }

    /// `resetHighsOptions()`.
    pub fn reset_highs_options(&mut self) -> HighsStatus {
        self.deprecation_message("resetHighsOptions", "resetOptions");
        self.reset_options()
    }

    /// `writeHighsOptions(filename, report_only_non_default_values)`
    /// (`true` by default).
    pub fn write_highs_options(&mut self, filename: &str, report_only_non_default_values: bool) -> HighsStatus {
        self.deprecation_message("writeHighsOptions", "writeOptions");
        self.write_options(filename, report_only_non_default_values)
    }

    /// `setHighsLogfile(logfile)`: the stream is ignored; output is
    /// switched off (directly, without `optionChangeAction`).
    pub fn set_highs_logfile(&mut self) -> HighsStatus {
        self.deprecation_message("setHighsLogfile", "None");
        self.options_.borrow().output_flag.set(false);
        HighsStatus::Ok
    }

    /// `setHighsOutput(output)`: as `setHighsLogfile`.
    pub fn set_highs_output(&mut self) -> HighsStatus {
        self.deprecation_message("setHighsOutput", "None");
        self.options_.borrow().output_flag.set(false);
        HighsStatus::Ok
    }

    /// `getHighsInfo()`.
    pub fn get_highs_info(&self) -> &HighsInfo {
        self.deprecation_message("getHighsInfo", "getInfo");
        self.get_info()
    }

    /// `getHighsInfoValue(info, HighsInt& value)`.
    pub fn get_highs_info_value_int(&mut self, info: &str, value: &mut HighsInt) -> HighsStatus {
        self.deprecation_message("getHighsInfoValue", "getInfoValue");
        self.get_info_value_int(info, value)
    }

    /// `getHighsInfoValue(info, double& value)`.
    pub fn get_highs_info_value_double(&self, info: &str, value: &mut f64) -> HighsStatus {
        self.deprecation_message("getHighsInfoValue", "getInfoValue");
        self.get_info_value_double(info, value)
    }

    /// `writeHighsInfo(filename)`.
    pub fn write_highs_info(&mut self, filename: &str) -> HighsStatus {
        self.deprecation_message("writeHighsInfo", "writeInfo");
        self.write_info(filename)
    }

    /// `getHighsInfinity()`.
    pub fn get_highs_infinity(&mut self) -> f64 {
        self.deprecation_message("getHighsInfinity", "getInfinity");
        self.get_infinity()
    }

    /// `getHighsRunTime()`.
    pub fn get_highs_run_time(&mut self) -> f64 {
        self.deprecation_message("getHighsRunTime", "getRunTime");
        self.get_run_time()
    }

    /// `getModelStatus(const bool scaled_model)`.
    pub fn get_model_status_scaled(&self, _scaled_model: bool) -> &HighsModelStatus {
        self.deprecation_message("getModelStatus(const bool scaled_model)", "getModelStatus()");
        &self.model_status_
    }
}
