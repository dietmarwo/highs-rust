//! Places where the original's behaviour is undefined for some input (an
//! indeterminate variable is read, an index is out of range). The port
//! takes a defined course there (it uses zero, or skips the access) and
//! calls `note`, so that a differential gate can tell that the input is
//! outside the domain on which the port can be compared.
//!
//! `note` costs a thread-local lookup and records nothing unless a caller
//! is inside `capture`.

use std::cell::RefCell;

thread_local! {
    static NOTES: RefCell<Option<Vec<&'static str>>> = const { RefCell::new(None) };
    static EMBED: RefCell<Option<Vec<&'static str>>> = const { RefCell::new(None) };
    /// Notes made outside any `capture`, kept once `collect_outside_capture`
    /// has been called (by a program such as the `highs` binary).
    static OUTSIDE: RefCell<Option<Vec<&'static str>>> = const { RefCell::new(None) };
}

/// Records that the original's behaviour is undefined here (the hazard
/// number of `PLAN.md` and a short description).
pub fn note(what: &'static str) {
    EMBED.with(|notes| {
        if let Some(notes) = notes.borrow_mut().as_mut() {
            notes.push(what);
        }
    });
    let captured = NOTES.with(|n| {
        if let Some(v) = n.borrow_mut().as_mut() {
            v.push(what);
            true
        } else {
            false
        }
    });
    if !captured {
        OUTSIDE.with(|o| {
            if let Some(v) = o.borrow_mut().as_mut() {
                v.push(what);
            }
        });
    }
}

/// Not part of the original: from now on, this thread keeps the notes made
/// outside any `capture` (without it they are dropped), so that a program
/// can tell at its end that its run left the domain on which the port is
/// compared. `not_ported` and `endless` still panic outside a capture.
pub fn collect_outside_capture() {
    OUTSIDE.with(|o| {
        let mut o = o.borrow_mut();
        if o.is_none() {
            *o = Some(Vec::new());
        }
    });
}

/// The notes kept by `collect_outside_capture`, in the order they were made
/// (empty if collecting was never switched on).
pub fn collected_outside_capture() -> Vec<&'static str> {
    OUTSIDE.with(|o| o.borrow().clone().unwrap_or_default())
}

/// Runs `f` and returns what it noted.
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, Vec<&'static str>) {
    /// Restores the previous capture, also when `f` unwinds.
    struct Restore(Option<Option<Vec<&'static str>>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            if let Some(saved) = self.0.take() {
                NOTES.with(|n| *n.borrow_mut() = saved);
            }
        }
    }
    let mut guard = Restore(Some(NOTES.with(|n| n.borrow_mut().replace(Vec::new()))));
    let r = f();
    let notes = NOTES.with(|n| n.borrow_mut().take().unwrap_or_default());
    NOTES.with(|n| *n.borrow_mut() = guard.0.take().unwrap());
    (r, notes)
}

/// Code the port does not have yet (the primal simplex until stage 7e):
/// noted inside `capture`, so that a gate can reject the input; a panic
/// otherwise.
pub fn not_ported(what: &'static str) {
    outside(what, "not yet ported");
}

/// A loop that the original repeats without end for this input: the port
/// stops it. Noted inside `capture`; a panic otherwise.
pub fn endless(what: &'static str) {
    outside(what, "the original does not end");
}

fn outside(what: &'static str, kind: &str) {
    let capturing = NOTES.with(|n| n.borrow().is_some());
    let embedding = EMBED.with(|notes| notes.borrow().is_some());
    if capturing && !embedding {
        note(what);
    } else {
        panic!("{kind}: {what}");
    }
}

// Embedding keeps stubs as immediate unwinds, preserving the behaviour of an
// unguarded call while retaining ordinary notes even if the operation panics.
pub(crate) fn observe_embedding<R>(work: impl FnOnce() -> R) -> (R, Vec<&'static str>) {
    struct Restore(Option<Vec<&'static str>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            EMBED.with(|slot| {
                *slot.borrow_mut() = self.0.take();
            });
        }
    }

    let _restore = Restore(EMBED.with(|slot| slot.borrow_mut().replace(Vec::new())));
    let result = work();
    let notes = EMBED.with(|slot| slot.borrow_mut().take().unwrap_or_default());
    (result, notes)
}
