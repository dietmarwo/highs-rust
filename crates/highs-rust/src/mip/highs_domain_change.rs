//! Port of `highs/mip/HighsDomainChange.h`, from HiGHS (MIT).

use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum HighsBoundType {
    Lower,
    Upper,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HighsDomainChange {
    pub boundval: f64,
    pub column: HighsInt,
    pub boundtype: HighsBoundType,
}

impl HighsDomainChange {
    /// `operator<`: the numerical bound comparison is C++ `double <`.
    pub fn less_than(&self, other: &Self) -> bool {
        if self.column != other.column {
            return self.column < other.column;
        }
        if self.boundtype != other.boundtype {
            return self.boundtype < other.boundtype;
        }
        self.boundval < other.boundval
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HighsSubstitution {
    pub substcol: HighsInt,
    pub staycol: HighsInt,
    pub scale: f64,
    pub offset: f64,
}
