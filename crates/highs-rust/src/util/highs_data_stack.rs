//! Port of `highs/util/HighsDataStack.h`: a byte stack that the postsolve
//! stack uses to store reductions. Values are pushed as their object bytes
//! (`memcpy` in the original) and popped in reverse order.
//!
//! The stored bytes are only read back by the same program, but their sizes
//! are observable through `getCurrentDataSize`, so every item type reports
//! the `sizeof` of its C++ counterpart.

/// A value the data stack can hold: `SIZE` is `sizeof(T)` in C++.
pub trait DataStackItem: Sized {
    const SIZE: usize;
    fn write(&self, out: &mut [u8]);
    fn read(inp: &[u8]) -> Self;
}

macro_rules! stack_prim {
    ($($t:ty),*) => {$(
        impl DataStackItem for $t {
            const SIZE: usize = std::mem::size_of::<$t>();
            #[inline]
            fn write(&self, out: &mut [u8]) {
                out.copy_from_slice(&self.to_le_bytes());
            }
            #[inline]
            fn read(inp: &[u8]) -> Self {
                <$t>::from_le_bytes(inp.try_into().expect("size"))
            }
        }
    )*};
}
stack_prim!(u8, i8, u16, i16, u32, i32, u64, i64, f64, usize);

impl DataStackItem for bool {
    const SIZE: usize = 1;
    fn write(&self, out: &mut [u8]) {
        out[0] = *self as u8;
    }
    fn read(inp: &[u8]) -> Self {
        inp[0] != 0
    }
}

#[derive(Clone, Debug, Default)]
pub struct HighsDataStack {
    data: Vec<u8>,
    position: usize,
}

impl HighsDataStack {
    pub fn new() -> Self {
        Self::default()
    }

    /// `resetPosition()`.
    pub fn reset_position(&mut self) {
        self.position = self.data.len();
    }

    /// `push(const T&)`.
    pub fn push<T: DataStackItem>(&mut self, r: &T) {
        let data_size = self.data.len();
        self.data.resize(data_size + T::SIZE, 0);
        r.write(&mut self.data[data_size..data_size + T::SIZE]);
    }

    /// `pop(T&)`.
    pub fn pop<T: DataStackItem>(&mut self) -> T {
        self.position -= T::SIZE;
        T::read(&self.data[self.position..self.position + T::SIZE])
    }

    /// `push(const std::vector<T>&)`: the elements, then their count as
    /// `size_t`.
    pub fn push_vec<T: DataStackItem>(&mut self, r: &[T]) {
        let mut offset = self.data.len();
        let num_data = r.len();
        self.data.resize(offset + num_data * T::SIZE + std::mem::size_of::<usize>(), 0);
        for x in r {
            x.write(&mut self.data[offset..offset + T::SIZE]);
            offset += T::SIZE;
        }
        num_data.write(&mut self.data[offset..offset + std::mem::size_of::<usize>()]);
    }

    /// `pop(std::vector<T>&)`.
    pub fn pop_vec<T: DataStackItem>(&mut self, r: &mut Vec<T>) {
        self.position -= std::mem::size_of::<usize>();
        let num_data = usize::read(&self.data[self.position..self.position + std::mem::size_of::<usize>()]);
        r.clear();
        if num_data != 0 {
            self.position -= num_data * T::SIZE;
            let mut p = self.position;
            for _ in 0..num_data {
                r.push(T::read(&self.data[p..p + T::SIZE]));
                p += T::SIZE;
            }
        }
    }

    /// `setPosition(position)`.
    pub fn set_position(&mut self, position: usize) {
        self.position = position;
    }

    /// `getCurrentDataSize()`.
    pub fn get_current_data_size(&self) -> usize {
        self.data.len()
    }

    /// The current read position (white-box access for the gate).
    pub fn position(&self) -> usize {
        self.position
    }
}
