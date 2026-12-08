//! Port of `highs/util/HighsDisjointSets.h`: union-find with path
//! compression; `MINIMAL_REPRESENTATIVE` selects the representative rule.

use crate::util::highs_int::HighsInt;

#[derive(Clone, Debug, Default)]
pub struct HighsDisjointSets<const MINIMAL_REPRESENTATIVE: bool = false> {
    sizes: Vec<HighsInt>,
    sets: Vec<HighsInt>,
    link_compression_stack: Vec<HighsInt>,
}

impl<const MINIMAL_REPRESENTATIVE: bool> HighsDisjointSets<MINIMAL_REPRESENTATIVE> {
    pub fn new(num_items: HighsInt) -> Self {
        let mut s = Self { sizes: Vec::new(), sets: Vec::new(), link_compression_stack: Vec::new() };
        s.reset(num_items);
        s
    }

    pub fn reset(&mut self, num_items: HighsInt) {
        self.sizes = vec![1; num_items as usize];
        self.sets.resize(num_items as usize, 0);
        for (i, s) in self.sets.iter_mut().enumerate() {
            *s = i as HighsInt;
        }
    }

    pub fn get_set(&mut self, mut item: HighsInt) -> HighsInt {
        let mut repr = self.sets[item as usize];
        if repr != self.sets[repr as usize] {
            loop {
                self.link_compression_stack.push(item);
                item = repr;
                repr = self.sets[repr as usize];
                if repr == self.sets[repr as usize] {
                    break;
                }
            }
            loop {
                let i = self.link_compression_stack.pop().expect("stack");
                self.sets[i as usize] = repr;
                if self.link_compression_stack.is_empty() {
                    break;
                }
            }
            self.sets[item as usize] = repr;
        }
        repr
    }

    pub fn get_set_size(&self, set: HighsInt) -> HighsInt {
        debug_assert!(self.sets[set as usize] == set);
        self.sizes[set as usize]
    }

    pub fn merge(&mut self, item1: HighsInt, item2: HighsInt) {
        let repr1 = self.get_set(item1);
        let repr2 = self.get_set(item2);
        if repr1 == repr2 {
            return;
        }
        let (r1, r2) = (repr1 as usize, repr2 as usize);
        if MINIMAL_REPRESENTATIVE {
            if repr2 > repr1 {
                self.sets[r2] = repr1;
                self.sizes[r1] += self.sizes[r2];
            } else {
                self.sets[r1] = repr2;
                self.sizes[r2] += self.sizes[r1];
            }
        } else if self.sizes[r1] > self.sizes[r2] {
            self.sets[r2] = repr1;
            self.sizes[r1] += self.sizes[r2];
        } else {
            self.sets[r1] = repr2;
            self.sizes[r2] += self.sizes[r1];
        }
    }

    /// The representative array (white-box access for the gate).
    pub fn raw_sets(&self) -> &[HighsInt] {
        &self.sets
    }

    pub fn raw_sizes(&self) -> &[HighsInt] {
        &self.sizes
    }
}
