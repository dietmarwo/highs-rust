//! Port of `highs/util/HighsComponent.h`: the base of solver components
//! (used by the presolve component).

#[derive(Clone, Debug, Default)]
pub struct HighsComponentData {
    pub is_valid: bool,
}

#[derive(Clone, Debug, Default)]
pub struct HighsComponentInfo {
    pub is_valid: bool,
}

#[derive(Clone, Debug, Default)]
pub struct HighsComponentOptions {
    pub is_valid: bool,
}

/// `class HighsComponent` with its pure virtual `clear()`.
pub trait HighsComponent {
    fn clear(&mut self);
    fn get_info(&self) -> &HighsComponentInfo;
    fn get_data(&self) -> &HighsComponentData;
    fn get_options(&self) -> &HighsComponentOptions;
}
