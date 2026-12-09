//! The record machinery shared by `HighsInfo` and `HighsRunData`
//! (`highs/lp_data/HighsInfo.{h,cpp}` and `HighsRunData.{h,cpp}`): a static
//! table of records (type, name, description, default) and functions that
//! look values up by name and report them.
//!
//! In the original each record holds a pointer to its field; here the
//! generated `record_value` and `record_address` map a record index to its
//! field. The two files are the same code with different names in their
//! messages, which `Flavor` carries.

use crate::cxx::printf::{format_bytes, Arg};
use crate::io::highs_io::{highs_insert_md_escapes, highs_log_user, HighsFileType, HighsLogOptions, LogStream};
use crate::lp_data::hconst::HighsLogType;
use crate::lp_data::highs_status::HighsStatus;
use crate::util::highs_int::{HighsInt, HIGHSINT_FORMAT};

/// A record's default value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RecordDefault {
    Int64(i64),
    Int(HighsInt),
    Double(f64),
}

/// A record's current value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RecordValue {
    Int64(i64),
    Int(HighsInt),
    Double(f64),
}

/// One record: the type code (`-1` int64, `1` HighsInt, `2` double), name,
/// description, advanced flag and default.
#[derive(Clone, Copy, Debug)]
pub struct RecordSpec {
    pub type_code: i32,
    pub name: &'static str,
    pub description: &'static str,
    pub advanced: bool,
    pub default: RecordDefault,
}

/// `InfoStatus` and `RunDataStatus` (same values).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordStatus {
    Ok = 0,
    Unknown,
    IllegalValue,
    Unavailable,
}

/// The names the two files use in their messages.
pub struct Flavor {
    /// `getInfoIndex: Info` or `getRunDataIndex: Run data`.
    pub index_prefix: &'static str,
    /// `getInfoValue: Info` or `getRunDataValue: RunData`.
    pub value_prefix: &'static str,
}

pub const INFO_FLAVOR: Flavor = Flavor { index_prefix: "getInfoIndex: Info", value_prefix: "getInfoValue: Info" };
pub const RUN_DATA_FLAVOR: Flavor =
    Flavor { index_prefix: "getRunDataIndex: Run data", value_prefix: "getRunDataValue: RunData" };

/// A table of records over a struct.
pub trait Records {
    fn specs() -> &'static [RecordSpec];
    fn value(&self, index: usize) -> RecordValue;
    fn address(&self, index: usize) -> usize;
}

/// `infoEntryTypeToString(type)`.
pub fn entry_type_to_string(type_code: i32) -> &'static str {
    match type_code {
        -1 => "int64_t",
        1 => "HighsInt",
        _ => "double",
    }
}

/// `getInfoIndex(report_log_options, name, records, index)`: `index` ends
/// at the number of records when the name is unknown.
pub fn get_index(
    flavor: &Flavor,
    report_log_options: &HighsLogOptions,
    name: &[u8],
    specs: &[RecordSpec],
    index: &mut HighsInt,
) -> RecordStatus {
    *index = 0;
    while (*index as usize) < specs.len() {
        if specs[*index as usize].name.as_bytes() == name {
            return RecordStatus::Ok;
        }
        *index += 1;
    }
    highs_log_user(
        report_log_options,
        HighsLogType::Error,
        &format!("{} \"%s\" is unknown\n", flavor.index_prefix),
        &[Arg::S(name)],
    );
    RecordStatus::Unknown
}

/// `checkInfo(report_log_options, records)`: no two records with the same
/// name or the same value pointer.
pub fn check_records<R: Records>(report_log_options: &HighsLogOptions, r: &R) -> RecordStatus {
    let specs = R::specs();
    let f = HIGHSINT_FORMAT;
    let mut error_found = false;
    let n = specs.len();
    for index in 0..n {
        let name = specs[index].name;
        for check_index in 0..n {
            if check_index == index {
                continue;
            }
            if specs[check_index].name == name {
                highs_log_user(
                    report_log_options,
                    HighsLogType::Error,
                    &format!("checkInfo: Info %{f} (\"%s\") has the same name as info %{f} \"%s\"\n"),
                    &[
                        Arg::I(index as i64),
                        Arg::S(name.as_bytes()),
                        Arg::I(check_index as i64),
                        Arg::S(specs[check_index].name.as_bytes()),
                    ],
                );
                error_found = true;
            }
        }
        let t = specs[index].type_code;
        if t == -1 || t == 1 || t == 2 {
            for check_index in 0..n {
                if check_index == index {
                    continue;
                }
                if specs[check_index].type_code == t && r.address(check_index) == r.address(index) {
                    highs_log_user(
                        report_log_options,
                        HighsLogType::Error,
                        &format!("checkInfo: Info %{f} (\"%s\") has the same value pointer as info %{f} (\"%s\")\n"),
                        &[
                            Arg::I(index as i64),
                            Arg::S(name.as_bytes()),
                            Arg::I(check_index as i64),
                            Arg::S(specs[check_index].name.as_bytes()),
                        ],
                    );
                    error_found = true;
                }
            }
        }
    }
    if error_found {
        return RecordStatus::IllegalValue;
    }
    highs_log_user(report_log_options, HighsLogType::Info, "checkInfo: Info are OK\n", &[]);
    RecordStatus::Ok
}

fn type_error(flavor: &Flavor, log_options: &HighsLogOptions, name: &[u8], type_code: i32, wanted: &str) {
    highs_log_user(
        log_options,
        HighsLogType::Error,
        &format!("{} \"%s\" requires value of type %s, not %s\n", flavor.value_prefix),
        &[Arg::S(name), Arg::S(entry_type_to_string(type_code).as_bytes()), Arg::S(wanted.as_bytes())],
    );
}

/// `getLocalInfoValue(..., int64_t& value)`: exists only in 32-bit builds
/// (in 64-bit builds `HighsInt` is `int64_t`).
#[cfg(not(feature = "highsint64"))]
pub fn get_value_int64<R: Records>(
    flavor: &Flavor,
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    r: &R,
    value: &mut i64,
) -> RecordStatus {
    let mut index = 0;
    let status = get_index(flavor, report_log_options, name, R::specs(), &mut index);
    if status != RecordStatus::Ok {
        return status;
    }
    if !valid {
        return RecordStatus::Unavailable;
    }
    let t = R::specs()[index as usize].type_code;
    if t != -1 {
        type_error(flavor, report_log_options, name, t, "int64_t");
        return RecordStatus::IllegalValue;
    }
    if let RecordValue::Int64(v) = r.value(index as usize) {
        *value = v;
    }
    RecordStatus::Ok
}

/// `getLocalInfoValue(..., HighsInt& value)`: in 64-bit builds also for
/// int64 records.
pub fn get_value_int<R: Records>(
    flavor: &Flavor,
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    r: &R,
    value: &mut HighsInt,
) -> RecordStatus {
    let mut index = 0;
    let status = get_index(flavor, report_log_options, name, R::specs(), &mut index);
    if status != RecordStatus::Ok {
        return status;
    }
    if !valid {
        return RecordStatus::Unavailable;
    }
    let t = R::specs()[index as usize].type_code;
    let wide = cfg!(feature = "highsint64");
    let type_ok = t == 1 || (wide && t == -1);
    if !type_ok {
        type_error(flavor, report_log_options, name, t, if wide { "HighsInt or int64_t" } else { "HighsInt" });
        return RecordStatus::IllegalValue;
    }
    match r.value(index as usize) {
        RecordValue::Int(v) => *value = v,
        RecordValue::Int64(v) => *value = v as HighsInt,
        RecordValue::Double(_) => unreachable!(),
    }
    RecordStatus::Ok
}

/// `getLocalInfoValue(..., double& value)`.
pub fn get_value_double<R: Records>(
    flavor: &Flavor,
    report_log_options: &HighsLogOptions,
    name: &[u8],
    valid: bool,
    r: &R,
    value: &mut f64,
) -> RecordStatus {
    let mut index = 0;
    let status = get_index(flavor, report_log_options, name, R::specs(), &mut index);
    if status != RecordStatus::Ok {
        return status;
    }
    if !valid {
        return RecordStatus::Unavailable;
    }
    let t = R::specs()[index as usize].type_code;
    if t != 2 {
        type_error(flavor, report_log_options, name, t, "double");
        return RecordStatus::IllegalValue;
    }
    if let RecordValue::Double(v) = r.value(index as usize) {
        *value = v;
    }
    RecordStatus::Ok
}

/// `getLocalInfoType(report_log_options, name, records, type)`: the type
/// code of the record.
pub fn get_type(
    flavor: &Flavor,
    report_log_options: &HighsLogOptions,
    name: &[u8],
    specs: &[RecordSpec],
    type_code: &mut i32,
) -> RecordStatus {
    let mut index = 0;
    let status = get_index(flavor, report_log_options, name, specs, &mut index);
    if status != RecordStatus::Ok {
        return status;
    }
    *type_code = specs[index as usize].type_code;
    RecordStatus::Ok
}

/// `writeInfoToFile(file, valid, records, file_type)`: nothing (a warning)
/// for an invalid record set unless writing documentation.
pub fn write_to_file<R: Records>(file: &LogStream, valid: bool, r: &R, file_type: HighsFileType) -> HighsStatus {
    let documentation_file = file_type == HighsFileType::Md;
    if !documentation_file && !valid {
        return HighsStatus::Warning;
    }
    report(file, r, file_type);
    HighsStatus::Ok
}

/// `reportInfo(file, records, file_type)`.
pub fn report<R: Records>(file: &LogStream, r: &R, file_type: HighsFileType) {
    for (index, spec) in R::specs().iter().enumerate() {
        report_one(file, spec, r.value(index), file_type);
    }
}

/// `reportInfo(file, record, file_type)` for one record.
pub fn report_one(file: &LogStream, spec: &RecordSpec, value: RecordValue, file_type: HighsFileType) {
    let name = spec.name.as_bytes();
    let description = spec.description.as_bytes();
    let (md_type, full_type) = match value {
        RecordValue::Int64(_) => ("long integer", "int64_t"),
        RecordValue::Int(_) => ("integer", "HighsInt"),
        RecordValue::Double(_) => ("double", "double"),
    };
    let (conv, arg) = match value {
        RecordValue::Int64(v) => ("%ld".to_string(), Arg::I(v)),
        RecordValue::Int(v) => (format!("%{HIGHSINT_FORMAT}"), Arg::I(v as i64)),
        RecordValue::Double(v) => ("%g".to_string(), Arg::F(v)),
    };
    let text = if file_type == HighsFileType::Md {
        let n = highs_insert_md_escapes(name);
        let d = highs_insert_md_escapes(description);
        format_bytes(&format!("## %s\n- %s\n- Type: {md_type}\n\n"), &[Arg::S(&n), Arg::S(&d)])
    } else if file_type == HighsFileType::Full {
        format_bytes(&format!("\n# %s\n# [type: {full_type}]\n%s = {conv}\n"), &[Arg::S(description), Arg::S(name), arg])
    } else {
        format_bytes(&format!("%-30s = {conv}\n"), &[Arg::S(name), arg])
    };
    file.write_all(&text);
}
