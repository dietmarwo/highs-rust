//! Port of `highs/util/HSet.h` and `HSet.cpp`: a set of non-negative
//! integers with O(1) add, remove and membership, keeping entries in the
//! order of insertion (with swap-remove).

use crate::util::highs_int::HighsInt;
use std::io::Write;

pub const MIN_ENTRY: HighsInt = 0;
pub const NO_POINTER: HighsInt = MIN_ENTRY - 1;

#[derive(Default)]
pub struct HSet {
    count_: HighsInt,
    entry_: Vec<HighsInt>,
    setup_: bool,
    debug_: bool,
    allow_assert_: bool,
    output_flag_: bool,
    log_file_: Option<Box<dyn Write>>,
    max_entry_: HighsInt,
    pointer_: Vec<HighsInt>,
}

impl HSet {
    pub fn new() -> Self {
        Self { allow_assert_: true, ..Default::default() }
    }

    /// `setup(size, max_entry, output_flag, log_stream, debug, allow_assert)`.
    pub fn setup(
        &mut self,
        size: HighsInt,
        max_entry: HighsInt,
        output_flag: bool,
        log_file: Option<Box<dyn Write>>,
        debug: bool,
        allow_assert: bool,
    ) -> bool {
        self.setup_ = false;
        if size <= 0 {
            return false;
        }
        if max_entry < MIN_ENTRY {
            return false;
        }
        self.max_entry_ = max_entry;
        self.debug_ = debug;
        self.allow_assert_ = allow_assert;
        self.output_flag_ = output_flag;
        self.log_file_ = log_file;
        self.entry_.resize(size as usize, 0);
        self.pointer_ = vec![NO_POINTER; (self.max_entry_ + 1) as usize];
        self.count_ = 0;
        self.setup_ = true;
        true
    }

    /// `setup(size, max_entry)` with the default arguments.
    pub fn setup_default(&mut self, size: HighsInt, max_entry: HighsInt) -> bool {
        self.setup(size, max_entry, false, None, false, true)
    }

    pub fn clear(&mut self) {
        if !self.setup_ {
            self.setup_default(1, 0);
        }
        self.pointer_ = vec![NO_POINTER; (self.max_entry_ + 1) as usize];
        self.count_ = 0;
        if self.debug_ {
            self.debug();
        }
    }

    pub fn add(&mut self, entry: HighsInt) -> bool {
        if entry < MIN_ENTRY {
            return false;
        }
        if !self.setup_ {
            self.setup_default(1, entry);
        }
        if entry > self.max_entry_ {
            // Can guarantee that pointers are in [0, max_entry_]
            self.pointer_.resize((entry + 1) as usize, 0);
            for ix in (self.max_entry_ + 1)..entry {
                self.pointer_[ix as usize] = NO_POINTER;
            }
            self.max_entry_ = entry;
        } else if self.pointer_[entry as usize] > NO_POINTER {
            // Duplicate
            if self.debug_ {
                self.debug();
            }
            return false;
        }
        // New entry
        let mut size = self.entry_.len() as HighsInt;
        if self.count_ == size {
            size += 1;
            self.entry_.resize(size as usize, 0);
        }
        self.pointer_[entry as usize] = self.count_;
        self.entry_[self.count_ as usize] = entry;
        self.count_ += 1;
        if self.debug_ {
            self.debug();
        }
        true
    }

    pub fn remove(&mut self, entry: HighsInt) -> bool {
        if !self.setup_ {
            self.setup_default(1, 0);
            if self.debug_ {
                self.debug();
            }
            return false;
        }
        if entry < MIN_ENTRY {
            return false;
        }
        if entry > self.max_entry_ {
            return false;
        }
        let pointer = self.pointer_[entry as usize];
        if pointer == NO_POINTER {
            return false;
        }
        self.pointer_[entry as usize] = NO_POINTER;
        if pointer < self.count_ - 1 {
            let last_entry = self.entry_[(self.count_ - 1) as usize];
            self.entry_[pointer as usize] = last_entry;
            self.pointer_[last_entry as usize] = pointer;
        }
        self.count_ -= 1;
        if self.debug_ {
            self.debug();
        }
        true
    }

    /// `in(entry)`.
    pub fn contains(&self, entry: HighsInt) -> bool {
        if entry < MIN_ENTRY {
            return false;
        }
        if entry > self.max_entry_ {
            return false;
        }
        self.pointer_[entry as usize] != NO_POINTER
    }

    pub fn count(&self) -> HighsInt {
        self.count_
    }

    /// `entry()`: the storage vector (entries beyond `count()` are stale).
    pub fn entry(&self) -> &[HighsInt] {
        &self.entry_
    }

    fn log(&mut self, s: &str) {
        if let Some(f) = self.log_file_.as_mut() {
            let _ = f.write_all(s.as_bytes());
        }
    }

    /// `debug()`.
    pub fn debug(&mut self) -> bool {
        if !self.setup_ {
            if self.output_flag_ {
                self.log("HSet: ERROR setup_ not called\n");
            }
            if self.allow_assert_ {
                debug_assert!(self.setup_);
            }
            return false;
        }
        let max_entry_ok = self.max_entry_ >= MIN_ENTRY;
        if !max_entry_ok {
            if self.output_flag_ {
                let s = format!("HSet: ERROR max_entry_ = {} < {}\n", self.max_entry_, MIN_ENTRY);
                self.log(&s);
                self.print();
            }
            if self.allow_assert_ {
                debug_assert!(max_entry_ok);
            }
            return false;
        }
        let size = self.entry_.len() as HighsInt;
        let size_count_ok = size >= self.count_;
        if !size_count_ok {
            if self.output_flag_ {
                let s = format!("HSet: ERROR entry_.size() = {} is less than count_ = {}\n", size, self.count_);
                self.log(&s);
                self.print();
            }
            if self.allow_assert_ {
                debug_assert!(size_count_ok);
            }
            return false;
        }
        let mut count: HighsInt = 0;
        for ix in 0..=self.max_entry_ {
            let pointer = self.pointer_[ix as usize];
            if pointer == NO_POINTER {
                continue;
            }
            let pointer_ok = pointer >= 0 && pointer < self.count_;
            if !pointer_ok {
                if self.output_flag_ {
                    let s = format!("HSet: ERROR pointer_[{}] = {} is not in [0, {}]\n", ix, pointer, self.count_);
                    self.log(&s);
                    self.print();
                }
                if self.allow_assert_ {
                    debug_assert!(pointer_ok);
                }
                return false;
            }
            count += 1;
            let entry = self.entry_[pointer as usize];
            let entry_ok = entry == ix;
            if !entry_ok {
                if self.output_flag_ {
                    let s = format!("HSet: ERROR entry_[{}] is {}, not {}\n", pointer, entry, ix);
                    self.log(&s);
                    self.print();
                }
                if self.allow_assert_ {
                    debug_assert!(entry_ok);
                }
                return false;
            }
        }
        let count_ok = count == self.count_;
        if !count_ok {
            if self.output_flag_ {
                let s = format!("HSet: ERROR pointer_ has {} pointers, not {}\n", count, self.count_);
                self.log(&s);
                self.print();
            }
            if self.allow_assert_ {
                debug_assert!(count_ok);
            }
            return false;
        }
        true
    }

    /// `print()`.
    pub fn print(&mut self) {
        if !self.setup_ || self.log_file_.is_none() {
            return;
        }
        let size = self.entry_.len();
        let mut s = format!("\nSet({}, {}):\n", size, self.max_entry_);
        s.push_str("Pointers: Pointers|");
        for ix in 0..=self.max_entry_ {
            if self.pointer_[ix as usize] != NO_POINTER {
                s.push_str(&format!(" {:4}", self.pointer_[ix as usize]));
            }
        }
        s.push('\n');
        s.push_str("          Entries |");
        for ix in 0..=self.max_entry_ {
            if self.pointer_[ix as usize] != NO_POINTER {
                s.push_str(&format!(" {:4}", ix));
            }
        }
        s.push('\n');
        s.push_str("Entries:  Indices |");
        for ix in 0..self.count_ {
            s.push_str(&format!(" {:4}", ix));
        }
        s.push('\n');
        s.push_str("          Entries |");
        for ix in 0..self.count_ {
            s.push_str(&format!(" {:4}", self.entry_[ix as usize]));
        }
        s.push('\n');
        self.log(&s);
    }
}
