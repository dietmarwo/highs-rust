//! Optional study observer for the serial solver, local to the calling thread.

use crate::lp_data::highs_lp::HighsLp;
use std::cell::{Cell, RefCell};

pub enum Event<'a> {
    Phase {
        name: &'static str,
        status: Option<&'static str>,
    },
    Model {
        name: &'static str,
        status: Option<&'a str>,
        lp: &'a HighsLp,
    },
    Progress {
        name: &'static str,
        status: &'a str,
        rows: i64,
        columns: i64,
        pivots: u64,
        nodes: Option<i64>,
        bound: f64,
        objective: f64,
    },
    Candidate {
        origin: &'static str,
    },
    Incumbent {
        origin: &'static str,
        objective: f64,
        point: &'a [f64],
    },
}

type Observer = Box<dyn for<'a> FnMut(Event<'a>)>;

thread_local! {
    static OBSERVER: RefCell<Option<Observer>> = RefCell::new(None);
    static MIP_DEPTH: Cell<usize> = Cell::new(0);
}

pub fn install(observer: Option<Observer>) {
    OBSERVER.with(|slot| *slot.borrow_mut() = observer);
}

pub(crate) struct MipScope;

impl Drop for MipScope {
    fn drop(&mut self) {
        MIP_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

pub(crate) fn enter_mip() -> MipScope {
    MIP_DEPTH.with(|depth| depth.set(depth.get() + 1));
    MipScope
}

pub(crate) fn mip_event<'a>(event: impl FnOnce() -> Event<'a>) {
    if MIP_DEPTH.with(Cell::get) == 1 {
        emit(event);
    }
}

pub(crate) fn lp_event<'a>(event: impl FnOnce() -> Event<'a>) {
    if MIP_DEPTH.with(Cell::get) == 0 {
        emit(event);
    }
}

fn emit<'a>(event: impl FnOnce() -> Event<'a>) {
    OBSERVER.with(|slot| {
        if let Some(observer) = slot.borrow_mut().as_mut() {
            observer(event());
        }
    });
}
