//! Port of `highs/io/LpReader.{h,cpp}`: the reader for the CPLEX LP format,
//! a hand-written recursive-descent parser over a lexer with up to eight
//! tokens of lookahead.
//!
//! The original reads the file in growing chunks; that only bounds memory,
//! so the port reads it whole (compressed input: see `io::zstr`). Lexing is
//! lazy and the parser makes exactly the same `peek` calls in the same
//! order, so a lexer error (a control character) is reported at the same
//! moment as in the original. C++ exceptions (`ParseError`) become `Err`.
//!
//! The column index is an `std::unordered_set` with a name hash, used only
//! for lookups, so a `HashMap` is equivalent. The Hessian entries are sorted
//! with `std::sort`, whose order of equal entries decides the order in which
//! they are summed: the port uses `cxx::algo::std_sort` (hazard H3).

use std::collections::HashMap;

use crate::cxx::algo::std_sort;
use crate::cxx::cstdlib::c_strtod;
use crate::cxx::printf::{format_bytes, Arg};
use crate::io::filereader::FilereaderRetcode;
use crate::io::highs_io::{highs_log_user, HighsLogOptions};
use crate::lp_data::hconst::{HessianFormat, HighsLogType, HighsVarType, MatrixFormat, ObjSense, K_HIGHS_INF};
use crate::model::highs_model::HighsModel;
use crate::util::highs_int::HighsInt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokenKind {
    Identifier,
    Number,
    Plus,
    Minus,
    Times,
    Divide,
    Power,
    OpenBracket,
    CloseBracket,
    Colon,
    Less,
    Greater,
    Equal,
    Implies,
    EndOfFile,
}

#[derive(Clone, Copy, Debug)]
struct Token {
    kind: TokenKind,
    pos: usize,
    len: usize,
    line: usize,
    line_start: bool,
    value: f64,
}

impl Default for Token {
    fn default() -> Self {
        Token { kind: TokenKind::EndOfFile, pos: 0, len: 0, line: 1, line_start: false, value: 0.0 }
    }
}

#[derive(Clone, Debug)]
struct Diagnostic {
    message: Vec<u8>,
    pos: usize,
    len: usize,
    line: usize,
    label: Vec<u8>,
    help: Vec<u8>,
}

/// `ParseError`, or (`io` set) the `std::ios_base::failure` that a zstr
/// stream with exceptions enabled throws on corrupt input; its `what()`.
#[derive(Debug)]
struct ParseError {
    diagnostic: Diagnostic,
    io: Option<Vec<u8>>,
}

type Res<T> = Result<T, ParseError>;

const K_MAX_WARNINGS: usize = 10;
const K_MAX_LOOKAHEAD: usize = 8;

/// `kZlibBufferSize`: the zstr buffer size the LP reader uses.
const K_ZLIB_BUFFER_SIZE: usize = 1 << 16;
const K_INITIAL_LEXER_BUFFER_SIZE: usize = 1 << 14;
const K_MAXIMUM_LEXER_BUFFER_SIZE: usize = 1 << 20;

/// `openFile(filename)`: what the reader sees, or `None` if it cannot be
/// opened (with zlib, `strict_fstream` throws and a failed stream is used).
fn open_file(filename: &[u8]) -> Option<crate::io::zstr::InputFile> {
    crate::io::zstr::open_input(filename, K_ZLIB_BUFFER_SIZE).ok()
}

fn is_utf8_continuation(c: u8) -> bool {
    (c & 0xC0) == 0x80
}

fn count_chars(text: &[u8], begin: usize, end: usize) -> usize {
    (begin..end).filter(|&i| !is_utf8_continuation(text[i])).count()
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// `renderDiagnostic(filename, line, line_pos, d)`.
fn render_diagnostic(filename: &[u8], line: &[u8], line_pos: usize, d: &Diagnostic) -> Vec<u8> {
    let line_end = line.len();
    let pos = d.pos.wrapping_sub(line_pos).min(line_end);
    let column = 1 + count_chars(line, 0, pos);
    const K_CONTEXT: usize = 40;
    let mut caret_end = (pos + d.len.min(K_CONTEXT)).min(line_end);
    while caret_end < line_end && is_utf8_continuation(line[caret_end]) {
        caret_end += 1;
    }
    let mut begin = 0;
    if pos > K_CONTEXT {
        begin = pos - K_CONTEXT;
        while begin < pos && is_utf8_continuation(line[begin]) {
            begin += 1;
        }
    }
    let mut end = line_end;
    if line_end - caret_end > K_CONTEXT {
        end = caret_end + K_CONTEXT;
        while end > caret_end && is_utf8_continuation(line[end]) {
            end -= 1;
        }
    }
    let mut excerpt: Vec<u8> = line[begin..end].iter().map(|&c| if c < 0x20 { b' ' } else { c }).collect();
    let mut caret_offset = count_chars(line, begin, pos);
    if begin > 0 {
        excerpt = cat(&[b"...", &excerpt]);
        caret_offset += 3;
    }
    if end < line_end {
        excerpt.extend_from_slice(b"...");
    }
    let num_caret = 1usize.max(count_chars(line, pos, caret_end));
    let line_str = d.line.to_string().into_bytes();
    let gutter = vec![b' '; line_str.len()];
    let mut out = cat(&[&d.message, b"\n"]);
    out.extend(cat(&[&gutter, b"--> ", filename, b":", &line_str, b":", column.to_string().as_bytes(), b"\n"]));
    out.extend(cat(&[&gutter, b" |\n"]));
    out.extend(cat(&[&line_str, b" | ", &excerpt, b"\n"]));
    out.extend(cat(&[&gutter, b" | ", &vec![b' '; caret_offset], &vec![b'^'; num_caret], b" ", &d.label, b"\n"]));
    if !d.help.is_empty() {
        out.extend(cat(&[&gutter, b" |\n"]));
        out.extend(cat(&[&gutter, b" = help: ", &d.help, b"\n"]));
    }
    out
}

/// `renderDiagnostics(filename, diagnostics)`: reopens the file and reads
/// it line by line with `std::getline` up to each diagnostic's line.
fn render_diagnostics(filename: &[u8], diagnostics: &[Diagnostic]) -> Vec<Vec<u8>> {
    let mut rendered = Vec::new();
    if diagnostics.is_empty() {
        return rendered;
    }
    // A getline that runs into a zstr error keeps what it extracted, and
    // the stream is bad afterwards: the same as reading the delivered bytes.
    let content = open_file(filename).map(|f| f.data).unwrap_or_default();
    let mut cursor = 0usize;
    let mut line: Vec<u8> = Vec::new();
    let mut line_number = 0usize;
    let mut line_pos = 0usize;
    let mut next_line_pos = 0usize;
    for d in diagnostics {
        while line_number < d.line {
            line.clear();
            if cursor < content.len() {
                let end = content[cursor..].iter().position(|&c| c == b'\n').map(|p| cursor + p);
                match end {
                    Some(e) => {
                        line.extend_from_slice(&content[cursor..e]);
                        cursor = e + 1;
                    }
                    None => {
                        line.extend_from_slice(&content[cursor..]);
                        cursor = content.len();
                    }
                }
            }
            line_pos = next_line_pos;
            next_line_pos += line.len() + 1;
            line_number += 1;
        }
        let keep = line.iter().rposition(|&c| c != b'\r').map(|p| p + 1).unwrap_or(0);
        let text = &line[..keep];
        rendered.push(render_diagnostic(filename, text, line_pos, d));
    }
    rendered
}

fn is_digit(c: i32) -> bool {
    (b'0' as i32..=b'9' as i32).contains(&c)
}

/// `isIdentifierChar(c)`: `c > 0x20 && c != 0x7F && strchr("\\:+-*^<>=[]", c)
/// == nullptr`. Bytes from 0x80 up are identifier characters (`strchr`
/// converts them to negative `char`s, which the operator list lacks).
fn is_identifier_char(c: i32) -> bool {
    c > 0x20 && c != 0x7F && !(c < 0x80 && b"\\:+-*^<>=[]".contains(&(c as u8)))
}

fn is_identifier_start(c: i32) -> bool {
    is_identifier_char(c) && c != b'/' as i32
}

/// C `isspace` in the "C" locale.
fn c_isspace(c: i32) -> bool {
    c == b' ' as i32 || (9..=13).contains(&c)
}

/// `Lexer`. The whole input is held, but reads are counted as the
/// original's `fill` makes them (chunks of 16 KiB doubling to 1 MiB), so
/// that a zstr error is raised by the same read that raises it there.
struct Lexer {
    buf: Vec<u8>,
    /// The `what()` of the exception at the end of `buf`, if any.
    error: Option<Vec<u8>>,
    /// Bytes read from the stream so far, the next chunk size, and whether
    /// a short read has been seen.
    read_total: usize,
    chunk: usize,
    eof: bool,
    pos: usize,
    line: usize,
    line_start: bool,
    last_end: usize,
    last_line: usize,
    tokens: [Token; K_MAX_LOOKAHEAD],
    first_token: usize,
    num_tokens: usize,
}

impl Lexer {
    fn new(input: crate::io::zstr::InputFile) -> Self {
        Lexer {
            buf: input.data,
            error: input.error,
            read_total: 0,
            chunk: K_INITIAL_LEXER_BUFFER_SIZE,
            eof: false,
            pos: 0,
            line: 1,
            line_start: true,
            last_end: 0,
            last_line: 1,
            tokens: [Token::default(); K_MAX_LOOKAHEAD],
            first_token: 0,
            num_tokens: 0,
        }
    }

    fn peek(&mut self, n: usize) -> Res<Token> {
        debug_assert!(n < K_MAX_LOOKAHEAD);
        while self.num_tokens <= n {
            let t = self.lex()?;
            self.tokens[(self.first_token + self.num_tokens) % K_MAX_LOOKAHEAD] = t;
            self.num_tokens += 1;
        }
        Ok(self.tokens[(self.first_token + n) % K_MAX_LOOKAHEAD])
    }

    fn next(&mut self) -> Res<Token> {
        let token = self.peek(0)?;
        self.first_token = (self.first_token + 1) % K_MAX_LOOKAHEAD;
        self.num_tokens -= 1;
        Ok(token)
    }

    fn data(&self, token: &Token) -> &[u8] {
        &self.buf[token.pos..token.pos + token.len]
    }

    fn text(&self, token: &Token) -> Vec<u8> {
        self.data(token).to_vec()
    }

    /// `at(pos)`, with `fill(pos)`: `in_.read(chunk)` until `pos` has been
    /// read or the stream ends. A read that would go past the bytes
    /// delivered before a zstr error throws.
    fn at(&mut self, pos: usize) -> Res<i32> {
        while pos >= self.read_total {
            if self.eof {
                return Ok(-1);
            }
            if let Some(what) = &self.error {
                if self.read_total + self.chunk > self.buf.len() {
                    return Err(ParseError {
                        io: Some(what.clone()),
                        diagnostic: Diagnostic {
                            message: Vec::new(),
                            pos: 0,
                            len: 0,
                            line: 0,
                            label: Vec::new(),
                            help: Vec::new(),
                        },
                    });
                }
            }
            let got = self.chunk.min(self.buf.len() - self.read_total);
            self.read_total += got;
            if got < self.chunk {
                self.eof = true;
            } else if self.chunk < K_MAXIMUM_LEXER_BUFFER_SIZE {
                self.chunk = (2 * self.chunk).min(K_MAXIMUM_LEXER_BUFFER_SIZE);
            }
        }
        Ok(self.buf[pos] as i32)
    }

    fn lex(&mut self) -> Res<Token> {
        let mut c = self.at(self.pos)?;
        while c >= 0 {
            if c == b'\\' as i32 {
                while c >= 0 && c != b'\n' as i32 {
                    self.pos += 1;
                    c = self.at(self.pos)?;
                }
                continue;
            }
            if c == b'\n' as i32 {
                self.line += 1;
                self.line_start = true;
            } else if c == b' ' as i32 || c == b'\t' as i32 {
            } else if (0x21..=0x7E).contains(&c) || !c_isspace(c) {
                break;
            }
            self.pos += 1;
            c = self.at(self.pos)?;
        }
        let mut token = Token::default();
        if c < 0 {
            token.pos = self.last_end;
            token.line = self.last_line;
            return Ok(token);
        }
        token.pos = self.pos;
        token.line = self.line;
        token.line_start = self.line_start;
        self.line_start = false;
        token.len = 1;
        let next = self.at(self.pos + 1)?;
        if is_digit(c) || (c == b'.' as i32 && is_digit(next)) {
            self.lex_number(&mut token)?;
        } else if is_identifier_start(c) {
            token.kind = TokenKind::Identifier;
            while is_identifier_char(self.at(self.pos + token.len)?) {
                token.len += 1;
            }
        } else if c == b'+' as i32 {
            token.kind = TokenKind::Plus;
        } else if c == b'-' as i32 {
            token.kind = TokenKind::Minus;
            if next == b'>' as i32 {
                token.kind = TokenKind::Implies;
                token.len = 2;
            }
        } else if c == b'*' as i32 {
            token.kind = TokenKind::Times;
        } else if c == b'/' as i32 {
            token.kind = TokenKind::Divide;
        } else if c == b'^' as i32 {
            token.kind = TokenKind::Power;
        } else if c == b'[' as i32 {
            token.kind = TokenKind::OpenBracket;
        } else if c == b']' as i32 {
            token.kind = TokenKind::CloseBracket;
        } else if c == b':' as i32 {
            token.kind = TokenKind::Colon;
        } else if c == b'<' as i32 || c == b'>' as i32 {
            token.kind = if c == b'<' as i32 { TokenKind::Less } else { TokenKind::Greater };
            if next == b'=' as i32 {
                token.len = 2;
            }
        } else if c == b'=' as i32 {
            token.kind = TokenKind::Equal;
            if next == b'<' as i32 {
                token.kind = TokenKind::Less;
            }
            if next == b'>' as i32 {
                token.kind = TokenKind::Greater;
            }
            if next == b'=' as i32 || next == b'<' as i32 || next == b'>' as i32 {
                token.len = 2;
            }
        } else {
            let shown = format_bytes("0x%02X", &[Arg::U(c as u64)]);
            return Err(ParseError {
                io: None,
                diagnostic: Diagnostic {
                    message: cat(&[b"unexpected control character ", &shown]),
                    pos: self.pos,
                    len: 1,
                    line: self.line,
                    label: b"this character is not valid in an LP file".to_vec(),
                    help: Vec::new(),
                },
            });
        }
        self.pos += token.len;
        self.last_end = self.pos;
        self.last_line = self.line;
        Ok(token)
    }

    fn lex_number(&mut self, token: &mut Token) -> Res<()> {
        let mut end = self.pos;
        while is_digit(self.at(end)?) {
            end += 1;
        }
        if self.at(end)? == b'.' as i32 {
            end += 1;
            while is_digit(self.at(end)?) {
                end += 1;
            }
        }
        let e = self.at(end)?;
        if e == b'e' as i32 || e == b'E' as i32 {
            let mut exponent = end + 1;
            let sign = self.at(exponent)?;
            if sign == b'+' as i32 || sign == b'-' as i32 {
                exponent += 1;
            }
            if is_digit(self.at(exponent)?) {
                end = exponent;
                while is_digit(self.at(end)?) {
                    end += 1;
                }
            }
        }
        token.kind = TokenKind::Number;
        token.len = end - self.pos;
        token.value = c_strtod(self.data(token)).0;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section {
    None,
    Minimize,
    Maximize,
    Constraints,
    Bounds,
    General,
    Binary,
    Semi,
    Sos,
    End,
}

#[derive(Clone, Copy)]
struct RowEntry {
    col: HighsInt,
    value: f64,
    repeated: bool,
}

#[derive(Clone, Copy)]
struct HessianEntry {
    col: HighsInt,
    row: HighsInt,
    value: f64,
}

const K_ROW_PREFIX: &[u8] = b"HiGHS_R";

const K_KEYWORDS: &[(&[u8], Section)] = &[
    (b"minimize", Section::Minimize),
    (b"minimise", Section::Minimize),
    (b"minimum", Section::Minimize),
    (b"min", Section::Minimize),
    (b"maximize", Section::Maximize),
    (b"maximise", Section::Maximize),
    (b"maximum", Section::Maximize),
    (b"max", Section::Maximize),
    (b"st", Section::Constraints),
    (b"s.t.", Section::Constraints),
    (b"st.", Section::Constraints),
    (b"bounds", Section::Bounds),
    (b"bound", Section::Bounds),
    (b"general", Section::General),
    (b"generals", Section::General),
    (b"gen", Section::General),
    (b"integer", Section::General),
    (b"integers", Section::General),
    (b"binary", Section::Binary),
    (b"binaries", Section::Binary),
    (b"bin", Section::Binary),
    (b"semi", Section::Semi),
    (b"semis", Section::Semi),
    (b"sos", Section::Sos),
    (b"end", Section::End),
];

fn is_comparison(token: &Token) -> bool {
    matches!(token.kind, TokenKind::Less | TokenKind::Greater | TokenKind::Equal)
}

fn is_sign(token: &Token) -> bool {
    matches!(token.kind, TokenKind::Plus | TokenKind::Minus)
}

/// `Parser::quote(data, len)`.
fn quote(data: &[u8]) -> Vec<u8> {
    const K_MAX_LENGTH: usize = 30;
    let mut len = data.len();
    if len <= K_MAX_LENGTH {
        return cat(&[b"`", data, b"`"]);
    }
    len = K_MAX_LENGTH;
    while len > 0 && is_utf8_continuation(data[len]) {
        len -= 1;
    }
    if len == 0 {
        len = K_MAX_LENGTH;
    }
    cat(&[b"`", &data[..len], b"...`"])
}

/// `Parser`.
struct Parser<'a> {
    lexer: Lexer,
    model: &'a mut HighsModel,
    warnings: Vec<Diagnostic>,
    num_warnings: usize,
    col_index: HashMap<Vec<u8>, HighsInt>,
    has_integrality: bool,
    binary_cols: Vec<HighsInt>,
    hessian_entries: Vec<HessianEntry>,
    used_prefix: bool,
    prefix_ok: bool,
    row_entries: Vec<RowEntry>,
    row_has_constant: bool,
    col_slot: Vec<HighsInt>,
}

fn error<T>(token: &Token, message: Vec<u8>, label: &[u8], help: &[u8]) -> Res<T> {
    Err(ParseError {
        io: None,
        diagnostic: Diagnostic {
            message,
            pos: token.pos,
            len: token.len,
            line: token.line,
            label: label.to_vec(),
            help: help.to_vec(),
        },
    })
}

impl<'a> Parser<'a> {
    fn new(buf: crate::io::zstr::InputFile, model: &'a mut HighsModel) -> Self {
        model.lp_.a_matrix_.format_ = MatrixFormat::Rowwise;
        model.lp_.a_matrix_.start_ = vec![0];
        Parser {
            lexer: Lexer::new(buf),
            model,
            warnings: Vec::new(),
            num_warnings: 0,
            col_index: HashMap::new(),
            has_integrality: false,
            binary_cols: Vec::new(),
            hessian_entries: Vec::new(),
            used_prefix: false,
            prefix_ok: true,
            row_entries: Vec::new(),
            row_has_constant: false,
            col_slot: Vec::new(),
        }
    }

    fn equals_ignore_case(&self, token: &Token, lower: &[u8]) -> bool {
        if token.len != lower.len() {
            return false;
        }
        let data = self.lexer.data(token);
        (0..token.len).all(|i| data[i].to_ascii_lowercase() == lower[i])
    }

    fn describe(&self, token: &Token) -> Vec<u8> {
        if token.kind == TokenKind::EndOfFile {
            return b"end of file".to_vec();
        }
        quote(self.lexer.data(token))
    }

    fn warning(&mut self, token: &Token, message: Vec<u8>, label: &[u8], help: &[u8]) {
        let n = self.num_warnings;
        self.num_warnings += 1;
        if n < K_MAX_WARNINGS {
            self.warnings.push(Diagnostic {
                message,
                pos: token.pos,
                len: token.len,
                line: token.line,
                label: label.to_vec(),
                help: help.to_vec(),
            });
        }
    }

    /// `keywordAt(i, num_tokens)`.
    fn keyword_at(&mut self, i: usize, num_tokens: &mut usize) -> Res<Section> {
        let token = self.lexer.peek(i)?;
        if token.kind != TokenKind::Identifier || !token.line_start {
            return Ok(Section::None);
        }
        let second = self.lexer.peek(i + 1)?;
        if second.kind == TokenKind::Colon {
            return Ok(Section::None);
        }
        *num_tokens = 2;
        if (self.equals_ignore_case(&token, b"subject") && self.equals_ignore_case(&second, b"to"))
            || (self.equals_ignore_case(&token, b"such") && self.equals_ignore_case(&second, b"that"))
        {
            return Ok(if second.line_start { Section::None } else { Section::Constraints });
        }
        *num_tokens = 3;
        if self.equals_ignore_case(&token, b"semi") && second.kind == TokenKind::Minus && !second.line_start {
            let third = self.lexer.peek(i + 2)?;
            if third.kind == TokenKind::Identifier
                && !third.line_start
                && self.equals_ignore_case(&third, b"continuous")
            {
                return Ok(Section::Semi);
            }
        }
        *num_tokens = 1;
        for &(word, section) in K_KEYWORDS {
            if self.equals_ignore_case(&token, word) {
                return Ok(section);
            }
        }
        Ok(Section::None)
    }

    fn at_keyword(&mut self) -> Res<bool> {
        let mut num_tokens = 0;
        Ok(self.keyword_at(0, &mut num_tokens)? != Section::None)
    }

    fn at_section_end(&mut self) -> Res<bool> {
        Ok(self.lexer.peek(0)?.kind == TokenKind::EndOfFile || self.at_keyword()?)
    }

    fn is_keyword_word(&self, token: &Token) -> bool {
        if self.equals_ignore_case(token, b"subject") || self.equals_ignore_case(token, b"such") {
            return true;
        }
        K_KEYWORDS.iter().any(|&(word, _)| self.equals_ignore_case(token, word))
    }

    fn keyword_help(&self, token: &Token) -> Vec<u8> {
        if token.kind != TokenKind::Identifier || token.line_start || !self.is_keyword_word(token) {
            return Vec::new();
        }
        cat(&[b"section keywords like ", &self.describe(token), b" must be at the start of a line"])
    }

    fn column_name(&self, col: HighsInt) -> &[u8] {
        &self.model.lp_.col_names_[col as usize]
    }

    /// `getColumn(token)`.
    fn get_column(&mut self, token: &Token) -> HighsInt {
        let query = self.lexer.text(token);
        if let Some(&col) = self.col_index.get(&query) {
            return col;
        }
        let lp = &mut self.model.lp_;
        let col = lp.col_names_.len() as HighsInt;
        lp.col_names_.push(query.clone());
        self.col_index.insert(query, col);
        lp.col_cost_.push(0.0);
        lp.col_lower_.push(0.0);
        lp.col_upper_.push(K_HIGHS_INF);
        lp.integrality_.push(HighsVarType::Continuous);
        self.col_slot.push(-1);
        col
    }

    /// `parse()`.
    fn parse(&mut self) -> Res<()> {
        if self.lexer.peek(0)?.kind == TokenKind::EndOfFile {
            return Ok(());
        }
        let mut have_objective = false;
        let mut objective_line = 0usize;
        loop {
            let token = self.lexer.peek(0)?;
            let mut num_tokens = 0usize;
            let section = self.keyword_at(0, &mut num_tokens)?;
            if section == Section::None {
                if token.kind == TokenKind::EndOfFile {
                    return error(
                        &token,
                        b"expected `end`, found end of file".to_vec(),
                        b"expected `end` after this",
                        b"an LP file must finish with the keyword `end`",
                    );
                }
                return error(
                    &token,
                    cat(&[b"expected a section keyword, found ", &self.describe(&token)]),
                    b"expected a keyword like `minimize` or `maximize`",
                    b"an LP file must start with a section keyword",
                );
            }
            for _ in 0..num_tokens {
                self.lexer.next()?;
            }
            match section {
                Section::Minimize | Section::Maximize => {
                    if have_objective {
                        return error(
                            &token,
                            b"the objective is defined more than once".to_vec(),
                            b"second objective section",
                            &cat(&[b"the first objective section is on line ", objective_line.to_string().as_bytes()]),
                        );
                    }
                    have_objective = true;
                    objective_line = token.line;
                    self.model.lp_.sense_ =
                        if section == Section::Minimize { ObjSense::Minimize } else { ObjSense::Maximize };
                    self.parse_objective()?;
                }
                Section::Constraints => {
                    while !self.at_section_end()? {
                        self.parse_constraint()?;
                    }
                }
                Section::Bounds => {
                    while !self.at_section_end()? {
                        self.parse_bound()?;
                    }
                }
                Section::General | Section::Binary | Section::Semi => self.parse_variable_list(section)?,
                Section::Sos => {
                    return error(&token, b"SOS constraints are not supported by HiGHS".to_vec(), b"SOS section", b"");
                }
                _ => {
                    let after = self.lexer.peek(0)?;
                    if after.kind != TokenKind::EndOfFile {
                        return error(
                            &after,
                            cat(&[b"expected end of file, found ", &self.describe(&after)]),
                            b"unexpected content after `end`",
                            b"",
                        );
                    }
                    return Ok(());
                }
            }
        }
    }

    /// `parseName(name)`.
    fn parse_name(&mut self, name: &mut Vec<u8>) -> Res<bool> {
        let kind = self.lexer.peek(0)?.kind;
        if (kind != TokenKind::Identifier && kind != TokenKind::Number) || self.lexer.peek(1)?.kind != TokenKind::Colon {
            return Ok(false);
        }
        let t = self.lexer.next()?;
        *name = self.lexer.text(&t);
        self.lexer.next()?; // :
        Ok(true)
    }

    /// `parseNumber(label)`.
    fn parse_number(&mut self, label: &[u8]) -> Res<f64> {
        let mut sign = 1.0;
        while is_sign(&self.lexer.peek(0)?) {
            if self.lexer.next()?.kind == TokenKind::Minus {
                sign = -sign;
            }
        }
        let token = self.lexer.peek(0)?;
        if token.kind == TokenKind::Number {
            self.lexer.next()?;
            return Ok(sign * token.value);
        }
        if token.kind == TokenKind::Identifier
            && (self.equals_ignore_case(&token, b"inf") || self.equals_ignore_case(&token, b"infinity"))
        {
            self.lexer.next()?;
            return Ok(sign * K_HIGHS_INF);
        }
        let help = self.keyword_help(&token);
        error(&token, cat(&[b"expected a number, found ", &self.describe(&token)]), label, &help)
    }

    /// `parseVariable(label, var)`.
    fn parse_variable(&mut self, label: &[u8], var: &mut Token) -> Res<HighsInt> {
        *var = self.lexer.peek(0)?;
        if var.kind != TokenKind::Identifier || self.at_keyword()? {
            let v = *var;
            return error(&v, cat(&[b"expected a variable, found ", &self.describe(&v)]), label, b"");
        }
        let t = self.lexer.next()?;
        Ok(self.get_column(&t))
    }

    fn parse_variable_only(&mut self, label: &[u8]) -> Res<HighsInt> {
        let mut var = Token::default();
        self.parse_variable(label, &mut var)
    }

    /// `checkNewLine(label, help)`.
    fn check_new_line(&mut self, label: &[u8], help: &[u8]) -> Res<()> {
        let token = self.lexer.peek(0)?;
        if token.kind != TokenKind::EndOfFile && !token.line_start {
            return error(&token, cat(&[b"expected a new line, found ", &self.describe(&token)]), label, help);
        }
        Ok(())
    }

    /// `parseObjective()`.
    fn parse_objective(&mut self) -> Res<()> {
        let mut name = std::mem::take(&mut self.model.lp_.objective_name_);
        let r = self.parse_name(&mut name);
        self.model.lp_.objective_name_ = name;
        r?;
        self.parse_expression(true)
    }

    /// `parseExpression(objective)`.
    fn parse_expression(&mut self, objective: bool) -> Res<()> {
        let mut first = true;
        loop {
            let token = self.lexer.peek(0)?;
            if token.kind == TokenKind::EndOfFile || self.at_keyword()? || (!objective && is_comparison(&token)) {
                return Ok(());
            }
            let mut has_sign = false;
            let mut sign = 1.0;
            while is_sign(&self.lexer.peek(0)?) {
                if self.lexer.next()?.kind == TokenKind::Minus {
                    sign = -sign;
                }
                has_sign = true;
            }
            if !first && !has_sign {
                let mut help = self.keyword_help(&token);
                let next = self.lexer.peek(1)?;
                if token.kind == TokenKind::Number
                    && next.kind == TokenKind::Identifier
                    && next.pos == token.pos + token.len
                {
                    let mut name = token;
                    name.len += next.len;
                    help = cat(&[&self.describe(&name), b" looks like a name, but names cannot start with a digit"]);
                }
                if help.is_empty() {
                    help = b"terms in an expression must be separated by `+` or `-`".to_vec();
                }
                return error(
                    &token,
                    cat(&[b"expected `+` or `-`, found ", &self.describe(&token)]),
                    b"expected `+` or `-` before this",
                    &help,
                );
            }
            self.parse_term(sign, objective, &token)?;
            first = false;
        }
    }

    /// `parseTerm(sign, objective, start)`.
    fn parse_term(&mut self, sign: f64, objective: bool, start: &Token) -> Res<()> {
        let token = self.lexer.peek(0)?;
        let has_sign = start.pos != token.pos;
        if token.kind == TokenKind::Number {
            self.lexer.next()?;
            let coef = sign * token.value;
            let next = self.lexer.peek(0)?;
            if next.kind == TokenKind::Times {
                self.lexer.next()?;
                let mut var = Token::default();
                let col = self.parse_variable(b"expected a variable after `*`", &mut var)?;
                self.add_variable_term(col, &var, coef, objective)?;
            } else if next.kind == TokenKind::Identifier && !self.at_keyword()? {
                let var = self.lexer.next()?;
                let col = self.get_column(&var);
                self.add_variable_term(col, &var, coef, objective)?;
            } else if next.kind == TokenKind::OpenBracket {
                return error(
                    &next,
                    b"expected `+` or `-`, found `[`".to_vec(),
                    b"expected `+` or `-` before this",
                    b"a coefficient cannot multiply `[ ]`; move it inside the brackets",
                );
            } else if objective {
                self.model.lp_.offset_ += coef;
            } else if coef != 0.0 && !self.row_has_constant {
                self.row_has_constant = true;
                let mut constant = *start;
                constant.len = token.pos + token.len - start.pos;
                self.warning(
                    &constant,
                    b"a constant on the left-hand side of a constraint is ignored".to_vec(),
                    b"this constant is ignored",
                    b"move the constant to the right-hand side",
                );
            }
        } else if token.kind == TokenKind::Identifier && !self.at_keyword()? {
            let var = self.lexer.next()?;
            let col = self.get_column(&var);
            self.add_variable_term(col, &var, sign, objective)?;
        } else if token.kind == TokenKind::OpenBracket {
            if !objective {
                return error(
                    &token,
                    b"quadratic constraints are not supported by HiGHS".to_vec(),
                    b"quadratic term in a constraint",
                    b"",
                );
            }
            self.parse_quadratic(sign)?;
        } else {
            let label: &[u8] = if has_sign {
                b"expected a number, a variable, or `[` after the sign"
            } else {
                b"expected a number, a variable, or `[`"
            };
            let help = if token.kind == TokenKind::Identifier {
                cat(&[&self.describe(&token), b" is a section keyword because it is at the start of a line"])
            } else {
                Vec::new()
            };
            return error(&token, cat(&[b"expected a term, found ", &self.describe(&token)]), label, &help);
        }
        Ok(())
    }

    /// `addVariableTerm(col, var, coef, objective)`.
    fn add_variable_term(&mut self, col: HighsInt, var: &Token, coef: f64, objective: bool) -> Res<()> {
        if objective {
            self.model.lp_.col_cost_[col as usize] += coef;
        } else {
            let slot = self.col_slot[col as usize];
            if slot < 0 {
                self.col_slot[col as usize] = self.row_entries.len() as HighsInt;
                self.row_entries.push(RowEntry { col, value: coef, repeated: false });
            } else {
                let repeated = self.row_entries[slot as usize].repeated;
                if !repeated {
                    let msg = cat(&[
                        b"variable ",
                        &quote(self.column_name(col)),
                        b" appears more than once in this constraint",
                    ]);
                    self.warning(var, msg, b"repeated here", b"the coefficients are summed");
                }
                let entry = &mut self.row_entries[slot as usize];
                entry.repeated = true;
                entry.value += coef;
            }
        }
        let next = self.lexer.peek(0)?;
        if next.kind == TokenKind::Times || next.kind == TokenKind::Power {
            return error(
                &next,
                b"quadratic terms must be inside `[` and `]`".to_vec(),
                &cat(&[b"unexpected ", &self.describe(&next), b" outside `[ ]`"]),
                b"",
            );
        }
        Ok(())
    }

    /// `parseQuadratic(sign)`.
    fn parse_quadratic(&mut self, sign: f64) -> Res<()> {
        let open = self.lexer.next()?;
        let first_entry = self.hessian_entries.len();
        let mut first = true;
        while self.lexer.peek(0)?.kind != TokenKind::CloseBracket {
            let token = self.lexer.peek(0)?;
            if token.kind == TokenKind::EndOfFile || self.at_keyword()? {
                return error(
                    &token,
                    cat(&[b"expected `]`, found ", &self.describe(&token)]),
                    b"expected `]` before this",
                    &cat(&[b"the `[` on line ", open.line.to_string().as_bytes(), b" is never closed"]),
                );
            }
            let mut has_sign = false;
            let mut term_sign = sign;
            while is_sign(&self.lexer.peek(0)?) {
                if self.lexer.next()?.kind == TokenKind::Minus {
                    term_sign = -term_sign;
                }
                has_sign = true;
            }
            if !first && !has_sign {
                return error(
                    &token,
                    cat(&[b"expected `+`, `-`, or `]`, found ", &self.describe(&token)]),
                    b"expected `+` or `-` before this",
                    b"terms in an expression must be separated by `+` or `-`",
                );
            }
            self.parse_quadratic_term(term_sign, 2.0)?;
            first = false;
        }
        self.lexer.next()?; // ]
        if self.lexer.peek(0)?.kind == TokenKind::Divide {
            self.lexer.next()?;
            let two = self.lexer.peek(0)?;
            if two.kind != TokenKind::Number || two.value != 2.0 {
                return error(
                    &two,
                    cat(&[b"expected `2`, found ", &self.describe(&two)]),
                    b"expected `2` after `/`",
                    b"the quadratic part of the objective can only be divided by 2",
                );
            }
            self.lexer.next()?;
            for e in &mut self.hessian_entries[first_entry..] {
                e.value /= 2.0;
            }
        }
        Ok(())
    }

    /// `parseQuadraticTerm(sign, scale)`.
    fn parse_quadratic_term(&mut self, sign: f64, scale: f64) -> Res<()> {
        let mut coef = sign * scale;
        if self.lexer.peek(0)?.kind == TokenKind::Number {
            coef *= self.lexer.next()?.value;
            if self.lexer.peek(0)?.kind == TokenKind::Times {
                self.lexer.next()?;
            }
        }
        let col1 = self.parse_variable_only(b"expected a variable in this term")?;
        let op = self.lexer.peek(0)?;
        let mut col2 = col1;
        if op.kind == TokenKind::Power {
            self.lexer.next()?;
            let two = self.lexer.peek(0)?;
            if two.kind != TokenKind::Number || two.value != 2.0 {
                return error(
                    &two,
                    cat(&[b"expected `2`, found ", &self.describe(&two)]),
                    b"expected `2` after `^`",
                    b"only squared terms like `x ^ 2` are supported",
                );
            }
            self.lexer.next()?;
        } else if op.kind == TokenKind::Times {
            self.lexer.next()?;
            col2 = self.parse_variable_only(b"expected a variable after `*`")?;
        } else {
            return error(
                &op,
                cat(&[b"expected `^` or `*`, found ", &self.describe(&op)]),
                b"expected `^ 2` or `* <variable>`",
                b"linear terms must be outside `[` and `]`",
            );
        }
        self.add_hessian_entry(col1, col2, coef);
        Ok(())
    }

    fn add_hessian_entry(&mut self, col1: HighsInt, col2: HighsInt, coef: f64) {
        if col1 == col2 {
            self.hessian_entries.push(HessianEntry { col: col1, row: col1, value: coef });
        } else {
            self.hessian_entries.push(HessianEntry { col: col1, row: col2, value: coef / 2.0 });
            self.hessian_entries.push(HessianEntry { col: col2, row: col1, value: coef / 2.0 });
        }
    }

    /// `checkUnsupportedConstraint()`.
    fn check_unsupported_constraint(&mut self) -> Res<()> {
        let token = self.lexer.peek(0)?;
        if (token.kind == TokenKind::Identifier || token.kind == TokenKind::Number)
            && self.lexer.peek(1)?.kind == TokenKind::Colon
            && self.lexer.peek(2)?.kind == TokenKind::Colon
        {
            return error(&token, b"SOS constraints are not supported by HiGHS".to_vec(), b"SOS constraint", b"");
        }
        if token.kind == TokenKind::Identifier
            && self.lexer.peek(1)?.kind == TokenKind::Equal
            && self.lexer.peek(2)?.kind == TokenKind::Number
            && self.lexer.peek(3)?.kind == TokenKind::Implies
        {
            let t3 = self.lexer.peek(3)?;
            return error(
                &t3,
                b"indicator constraints are not supported by HiGHS".to_vec(),
                b"indicator constraint",
                b"",
            );
        }
        Ok(())
    }

    /// `parseConstraint()`.
    fn parse_constraint(&mut self) -> Res<()> {
        self.check_unsupported_constraint()?;
        let mut name = Vec::new();
        if self.parse_name(&mut name)? {
            self.check_unsupported_constraint()?;
        }
        self.row_has_constant = false;
        self.parse_expression(false)?;
        let comparison = self.lexer.peek(0)?;
        if !is_comparison(&comparison) {
            let help = if comparison.kind == TokenKind::Identifier {
                cat(&[&self.describe(&comparison), b" is a section keyword because it is at the start of a line"])
            } else {
                Vec::new()
            };
            return error(
                &comparison,
                cat(&[b"expected a comparison, found ", &self.describe(&comparison)]),
                b"expected `<=`, `>=`, or `=` before this",
                &help,
            );
        }
        self.lexer.next()?;
        let rhs = self.parse_number(b"expected the right-hand side")?;
        let after = self.lexer.peek(0)?;
        if after.kind == TokenKind::Identifier && !after.line_start {
            return error(
                &after,
                cat(&[b"expected a new line, found ", &self.describe(&after)]),
                b"unexpected variable on the right-hand side",
                b"move the variables to the left-hand side",
            );
        }
        self.check_new_line(
            b"expected the constraint to end before this",
            b"a constraint ends with a comparison and a number; the next constraint must start on a new line",
        )?;
        let mut lower = -K_HIGHS_INF;
        let mut upper = K_HIGHS_INF;
        if comparison.kind != TokenKind::Less {
            lower = rhs;
        }
        if comparison.kind != TokenKind::Greater {
            upper = rhs;
        }
        self.finish_row(name, lower, upper);
        Ok(())
    }

    /// `finishRow(name, lower, upper)`.
    fn finish_row(&mut self, mut name: Vec<u8>, lower: f64, upper: f64) {
        let lp = &mut self.model.lp_;
        for entry in &self.row_entries {
            self.col_slot[entry.col as usize] = -1;
            if entry.value == 0.0 {
                continue;
            }
            lp.a_matrix_.index_.push(entry.col);
            lp.a_matrix_.value_.push(entry.value);
        }
        self.row_entries.clear();
        lp.a_matrix_.start_.push(lp.a_matrix_.index_.len() as HighsInt);
        if name.starts_with(K_ROW_PREFIX) {
            self.prefix_ok = false;
        } else if name.is_empty() {
            name = cat(&[K_ROW_PREFIX, lp.row_names_.len().to_string().as_bytes()]);
            self.used_prefix = true;
        }
        lp.row_names_.push(name);
        lp.row_lower_.push(lower);
        lp.row_upper_.push(upper);
    }

    /// `parseBound()`.
    fn parse_bound(&mut self) -> Res<()> {
        let token = self.lexer.peek(0)?;
        let infinity = self.equals_ignore_case(&token, b"inf") || self.equals_ignore_case(&token, b"infinity");
        if token.kind == TokenKind::Identifier && !infinity {
            let t = self.lexer.next()?;
            let col = self.get_column(&t) as usize;
            let op = self.lexer.peek(0)?;
            if op.kind == TokenKind::Identifier && self.equals_ignore_case(&op, b"free") {
                self.lexer.next()?;
                self.model.lp_.col_lower_[col] = -K_HIGHS_INF;
                self.model.lp_.col_upper_[col] = K_HIGHS_INF;
            } else if is_comparison(&op) {
                self.lexer.next()?;
                let value = self.parse_number(b"expected the value of the bound")?;
                if op.kind != TokenKind::Less {
                    self.model.lp_.col_lower_[col] = value;
                }
                if op.kind != TokenKind::Greater {
                    self.model.lp_.col_upper_[col] = value;
                }
            } else {
                return error(
                    &op,
                    cat(&[b"expected `free` or a comparison, found ", &self.describe(&op)]),
                    b"expected `free`, `<=`, `>=`, or `=`",
                    b"",
                );
            }
        } else {
            if !is_sign(&token) && token.kind != TokenKind::Number && !infinity {
                return error(
                    &token,
                    cat(&[b"expected a bound, found ", &self.describe(&token)]),
                    b"expected a variable or a number",
                    b"",
                );
            }
            let value = self.parse_number(b"expected a number")?;
            let op = self.lexer.peek(0)?;
            if !is_comparison(&op) {
                return error(
                    &op,
                    cat(&[b"expected a comparison, found ", &self.describe(&op)]),
                    b"expected `<=`, `>=`, or `=`",
                    b"",
                );
            }
            self.lexer.next()?;
            let col = self.parse_variable_only(b"expected a variable")? as usize;
            let op2 = self.lexer.peek(0)?;
            if is_comparison(&op2) {
                if op.kind == TokenKind::Equal {
                    return error(
                        &op,
                        b"a bound on both sides of a variable cannot use `=`".to_vec(),
                        b"expected `<=` or `>=`",
                        b"",
                    );
                }
                if op2.kind != op.kind {
                    let label: &[u8] = if op.kind == TokenKind::Less { b"expected `<=`" } else { b"expected `>=`" };
                    return error(
                        &op2,
                        b"the comparisons in a bound on both sides of a variable must match".to_vec(),
                        label,
                        b"",
                    );
                }
                self.lexer.next()?;
                let value2 = self.parse_number(b"expected the value of the bound")?;
                let lp = &mut self.model.lp_;
                lp.col_lower_[col] = if op.kind == TokenKind::Less { value } else { value2 };
                lp.col_upper_[col] = if op.kind == TokenKind::Less { value2 } else { value };
            } else {
                if op.kind != TokenKind::Greater {
                    self.model.lp_.col_lower_[col] = value;
                }
                if op.kind != TokenKind::Less {
                    self.model.lp_.col_upper_[col] = value;
                }
            }
        }
        self.check_new_line(b"expected the bound to end before this", b"each bound must be on its own line")
    }

    /// `parseVariableList(section)`.
    fn parse_variable_list(&mut self, section: Section) -> Res<()> {
        while !self.at_section_end()? {
            let col = self.parse_variable_only(b"expected a variable")? as usize;
            let t = self.model.lp_.integrality_[col];
            let semi = t == HighsVarType::SemiContinuous || t == HighsVarType::SemiInteger;
            let integer = t == HighsVarType::Integer || t == HighsVarType::SemiInteger;
            let new_type = if section == Section::Semi {
                if integer {
                    HighsVarType::SemiInteger
                } else {
                    HighsVarType::SemiContinuous
                }
            } else {
                if section == Section::Binary {
                    self.binary_cols.push(col as HighsInt);
                }
                if semi {
                    HighsVarType::SemiInteger
                } else {
                    HighsVarType::Integer
                }
            };
            self.model.lp_.integrality_[col] = new_type;
            self.has_integrality = true;
        }
        Ok(())
    }

    /// `finish(log_options)`.
    fn finish(&mut self, log_options: &HighsLogOptions) {
        let lp = &mut self.model.lp_;
        for &col in &self.binary_cols {
            if lp.col_upper_[col as usize] == K_HIGHS_INF {
                lp.col_upper_[col as usize] = 1.0;
            }
        }
        if !self.has_integrality {
            lp.integrality_.clear();
        }
        if self.used_prefix && !self.prefix_ok {
            lp.row_names_.clear();
            highs_log_user(
                log_options,
                HighsLogType::Warning,
                "Cannot create row name beginning \"HiGHS_R\" due to others with same prefix: row names cleared\n",
                &[],
            );
        }
        lp.num_col_ = lp.col_names_.len() as HighsInt;
        lp.num_row_ = lp.row_lower_.len() as HighsInt;
        lp.a_matrix_.num_col_ = lp.num_col_;
        lp.a_matrix_.num_row_ = lp.num_row_;
        lp.a_matrix_.ensure_colwise();
        let num_col = lp.num_col_;
        std_sort(&mut self.hessian_entries, |a: &HessianEntry, b: &HessianEntry| {
            a.col < b.col || (a.col == b.col && a.row < b.row)
        });
        let h = &mut self.model.hessian_;
        h.clear();
        h.start_.clear();
        let entries = &self.hessian_entries;
        let mut i = 0;
        while i < entries.len() {
            let entry = entries[i];
            let mut value = 0.0;
            while i < entries.len() && entries[i].col == entry.col && entries[i].row == entry.row {
                value += entries[i].value;
                i += 1;
            }
            if value == 0.0 {
                continue;
            }
            while (h.start_.len() as HighsInt) <= entry.col {
                h.start_.push(h.index_.len() as HighsInt);
            }
            h.index_.push(entry.row);
            h.value_.push(value);
        }
        if h.index_.is_empty() {
            h.clear();
        } else {
            h.dim_ = num_col;
            while (h.start_.len() as HighsInt) <= num_col {
                h.start_.push(h.index_.len() as HighsInt);
            }
            h.format_ = HessianFormat::Square;
        }
    }
}

/// `readLpFile(log_options, filename, model)`. `model` must be empty.
pub fn read_lp_file(log_options: &HighsLogOptions, filename: &[u8], model: &mut HighsModel) -> FilereaderRetcode {
    let buf = match open_file(filename) {
        Some(b) => b,
        None => return FilereaderRetcode::FileNotFound,
    };
    let mut parser = Parser::new(buf, model);
    if let Err(e) = parser.parse() {
        if let Some(what) = e.io {
            highs_log_user(
                log_options,
                HighsLogType::Error,
                "Error reading %s: %s\n",
                &[Arg::S(filename), Arg::S(&what)],
            );
            return FilereaderRetcode::ParserError;
        }
        let rendered = render_diagnostics(filename, std::slice::from_ref(&e.diagnostic));
        highs_log_user(log_options, HighsLogType::Error, "%s", &[Arg::S(&rendered[0])]);
        return FilereaderRetcode::ParserError;
    }
    parser.finish(log_options);
    let warnings = std::mem::take(&mut parser.warnings);
    for warning in render_diagnostics(filename, &warnings) {
        highs_log_user(log_options, HighsLogType::Warning, "%s", &[Arg::S(&warning)]);
    }
    if parser.num_warnings > K_MAX_WARNINGS {
        let num_hidden = parser.num_warnings - K_MAX_WARNINGS;
        highs_log_user(
            log_options,
            HighsLogType::Warning,
            "%d more warning%s not shown\n",
            &[Arg::I(num_hidden as i32 as i64), Arg::S(if num_hidden == 1 { b" was" } else { b"s were" })],
        );
    }
    if parser.num_warnings == 0 {
        FilereaderRetcode::Ok
    } else {
        FilereaderRetcode::Warning
    }
}
