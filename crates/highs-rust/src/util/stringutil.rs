//! Port of `highs/util/stringutil.h` and `stringutil.cpp`.
//!
//! C++ `std::string` holds bytes, so these functions work on byte strings:
//! the file readers must handle names that are not valid UTF-8 exactly as
//! the original does. Case conversion is that of the "C" locale (ASCII only).

/// `kDefaultNonChars`.
pub const K_DEFAULT_NON_CHARS: &[u8] = b"\t\n\x0b\x0c\r ";
pub const K_LEGAL_INTEGER_CHARACTERS: &[u8] = b"+-0123456789eE";
pub const K_LEGAL_DOUBLE_CHARACTERS: &[u8] = b".+-0123456789eE";

/// `tolower(std::string&)`.
pub fn tolower(s: &mut [u8]) {
    s.make_ascii_lowercase();
}

/// `toupper(std::string&)`.
pub fn toupper(s: &mut [u8]) {
    s.make_ascii_uppercase();
}

/// `std::string::find_first_not_of(chars, pos)`.
pub fn find_first_not_of(s: &[u8], chars: &[u8], pos: usize) -> Option<usize> {
    (pos..s.len()).find(|&i| !chars.contains(&s[i]))
}

/// `std::string::find_first_of(chars, pos)`.
pub fn find_first_of(s: &[u8], chars: &[u8], pos: usize) -> Option<usize> {
    (pos..s.len()).find(|&i| chars.contains(&s[i]))
}

/// `std::string::find_last_not_of(chars)`.
pub fn find_last_not_of(s: &[u8], chars: &[u8]) -> Option<usize> {
    (0..s.len()).rev().find(|&i| !chars.contains(&s[i]))
}

/// `ltrim(str, chars)`.
pub fn ltrim<'a>(s: &'a mut Vec<u8>, chars: &[u8]) -> &'a mut Vec<u8> {
    match find_first_not_of(s, chars, 0) {
        Some(p) => {
            s.drain(..p);
        }
        None => s.clear(), // erase(0, npos)
    }
    s
}

/// `rtrim(str, chars)`.
pub fn rtrim<'a>(s: &'a mut Vec<u8>, chars: &[u8]) -> &'a mut Vec<u8> {
    // erase(find_last_not_of(chars) + 1): npos + 1 wraps to 0
    let keep = match find_last_not_of(s, chars) {
        Some(p) => p + 1,
        None => 0,
    };
    s.truncate(keep);
    s
}

/// `trim(str, chars)`.
pub fn trim<'a>(s: &'a mut Vec<u8>, chars: &[u8]) -> &'a mut Vec<u8> {
    rtrim(s, chars);
    ltrim(s, chars)
}

/// `is_empty(char c, chars)`.
pub fn is_empty_char(c: u8, chars: &[u8]) -> bool {
    chars.contains(&c)
}

/// `is_empty(std::string& str, chars)`.
pub fn is_empty(s: &[u8], chars: &[u8]) -> bool {
    find_first_not_of(s, chars, 0).is_none()
}

/// `is_end(str, end, chars)`.
pub fn is_end(s: &[u8], end: usize, chars: &[u8]) -> bool {
    find_first_not_of(s, chars, end).is_none()
}

/// `first_word_end(str, start)`.
pub fn first_word_end(s: &[u8], start: usize) -> usize {
    let chars = b"\t\n\x0b\x0c\r ";
    let next_word_start = find_first_not_of(s, chars, start);
    let next_word_end = match next_word_start {
        Some(p) => find_first_of(s, chars, p),
        None => None,
    };
    match next_word_end {
        Some(e) if e <= s.len() => e,
        _ => s.len(),
    }
}

/// `first_word(str, start)`.
pub fn first_word(s: &[u8], start: usize) -> Vec<u8> {
    if start >= s.len() {
        return Vec::new();
    }
    let chars = b"\t\n\x0b\x0c\r ";
    let next_word_start = find_first_not_of(s, chars, start).expect("a word after start");
    let next_word_end = find_first_of(s, chars, next_word_start).unwrap_or(s.len());
    s[next_word_start..next_word_end].to_vec()
}

/// `joinString(begin, end, separator)`.
pub fn join_string<S: AsRef<[u8]>>(items: &[S], separator: &[u8]) -> Vec<u8> {
    let mut joined = Vec::new();
    for it in items {
        if !joined.is_empty() {
            joined.extend_from_slice(separator);
        }
        joined.extend_from_slice(it.as_ref());
    }
    joined
}

/// `is_substring_case(str, substring)`: ASCII case-insensitive search.
pub fn is_substring_case(s: &[u8], substring: &[u8]) -> bool {
    if substring.is_empty() {
        return true;
    }
    if substring.len() > s.len() {
        return false;
    }
    s.windows(substring.len()).any(|w| w.eq_ignore_ascii_case(substring))
}

/// `HighsTextTable<NumCols>`: a left-aligned text table.
#[derive(Clone, Debug)]
pub struct HighsTextTable<const N: usize> {
    headers: [String; N],
    widths: [usize; N],
    rows: Vec<[String; N]>,
}

impl<const N: usize> HighsTextTable<N> {
    pub fn new(headers: [String; N]) -> Self {
        let widths = std::array::from_fn(|i| headers[i].len());
        Self { headers, widths, rows: Vec::new() }
    }

    pub fn add_row(&mut self, row: [String; N]) {
        for i in 0..N {
            self.widths[i] = self.widths[i].max(row[i].len());
        }
        self.rows.push(row);
    }

    pub fn clear(&mut self) {
        self.rows.clear();
        self.widths = std::array::from_fn(|i| self.headers[i].len());
    }

    fn render_row(&self, out: &mut String, row: &[String; N], separator: &str) {
        for i in 0..N {
            if i != 0 {
                out.push_str(separator);
            }
            out.push_str(&row[i]);
            out.extend(std::iter::repeat(' ').take(self.widths[i] - row[i].len()));
        }
    }

    pub fn render(&self, separator: &str) -> String {
        let mut s = String::new();
        self.render_row(&mut s, &self.headers, separator);
        s.push('\n');
        s.extend(std::iter::repeat('-').take(self.widths[0]));
        for i in 1..N {
            s.push_str(separator);
            s.extend(std::iter::repeat('-').take(self.widths[i]));
        }
        for row in &self.rows {
            s.push('\n');
            self.render_row(&mut s, row, separator);
        }
        s
    }

    pub fn num_columns(&self) -> usize {
        N
    }

    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    /// `sortRows<Column>()`. HiGHS sorts rows with unique keys only, so the
    /// tie order of `std::sort` does not arise; a stable sort is used.
    pub fn sort_rows(&mut self, column: usize) {
        self.rows.sort_by(|a, b| a[column].as_bytes().cmp(b[column].as_bytes()));
    }
}
