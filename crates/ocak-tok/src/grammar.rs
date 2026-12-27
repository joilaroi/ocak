use crate::tokenizer::Tokenizer;

/// Enforces a token budget inside `<think>...</think>` blocks.
pub struct ThinkingGovernor {
    think_open: u32,
    think_close: u32,
    max_tokens: usize,
    in_thinking: bool,
    used: usize,
    forced_done: bool,
}

impl ThinkingGovernor {
    pub fn new(think_open: u32, think_close: u32, max_reasoning_tokens: usize) -> Self {
        Self {
            think_open,
            think_close,
            max_tokens: max_reasoning_tokens,
            in_thinking: false,
            used: 0,
            forced_done: false,
        }
    }

    /// For prompts that already end inside an open `<think>` block (templates that open it for
    /// the model): the budget counts from the first generated token.
    pub fn starting_in_thinking(mut self, in_thinking: bool) -> Self {
        self.in_thinking = in_thinking;
        self
    }

    pub fn observe(&mut self, tok: u32) {
        if tok == self.think_open {
            self.in_thinking = true;
            self.used = 0;
            self.forced_done = false;
        } else if tok == self.think_close {
            self.in_thinking = false;
        } else if self.in_thinking {
            self.used += 1;
        }
    }

    pub fn forced_next(&mut self) -> Option<u32> {
        if self.in_thinking && self.max_tokens > 0 && self.used >= self.max_tokens && !self.forced_done {
            self.forced_done = true;
            self.in_thinking = false;
            return Some(self.think_close);
        }
        None
    }

    pub fn in_thinking(&self) -> bool {
        self.in_thinking
    }
}

/// Pushdown byte automaton validating JSON syntax (RFC 8259).
#[derive(Debug)]
pub struct JsonGrammar {
    stack: Vec<Frame>,
    state: State,
    /// Whitespace bytes since the last JSON token, see `max_ws`.
    ws: usize,
    /// Last vocabulary mask (bit set = token allowed) and the exact grammar state it was built
    /// for: inside strings / numbers consecutive tokens usually see the same state, so masking is
    /// a bitset apply instead of stepping every token's bytes.
    mask_cache: std::cell::RefCell<Vec<MaskCache>>,
    /// The document must be an object (OpenAI `json_object` mode); otherwise any JSON value.
    top_object: bool,
}

impl Clone for JsonGrammar {
    /// Clones the parser state only: the mask cache (~1 MB at a 248k vocabulary) is a pure accelerator
    /// and rebuilds on demand, so copying it for every request would be wasted work.
    fn clone(&self) -> Self {
        Self {
            stack: self.stack.clone(),
            state: self.state,
            ws: self.ws,
            mask_cache: std::cell::RefCell::new(Vec::new()),
            top_object: self.top_object,
        }
    }
}

/// Masks kept per grammar: JSON output keeps returning to the same few structural states
/// (after a value, expecting a key, ...), which all missed a single-entry cache (1-3 ms to rebuild
/// at a 248k vocabulary vs 0.24 ms to apply). ~31 KB each at that vocabulary size.
const MASK_CACHE_ENTRIES: usize = 32;

#[derive(Debug, Clone)]
struct MaskCache {
    stack: Vec<Frame>,
    state: State,
    bits: Vec<u64>,
    /// Allowed tokens that start with whitespace, and how many bytes of it: whether they fit depends on `ws`, which
    /// is not part of the key (every indentation would need a mask of its own).
    ws_led: Vec<(u32, usize)>,
}

/// Deepest bracket nesting `json_object` mode accepts (stack frames; an object level briefly holds two).
const MAX_STACK: usize = 128;

/// Whitespace allowed between two JSON tokens: without a limit a model can write nothing else until `max_tokens`.
/// The base is llama.cpp's limit, the rest leaves room for an indentation of 4 at any depth.
const MAX_WS_BASE: usize = 20;
const MAX_WS_PER_LEVEL: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Frame {
    ObjectKeyOrEnd,
    ObjectKeyOnly,
    ObjectColon,
    ObjectCommaOrEnd,
    ArrayValueOrEnd,
    ArrayCommaOrEnd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    ExpectValue,
    /// `cont`: UTF-8 continuation bytes still expected, the next one in `lo..=hi` (rejects
    /// malformed, overlong and surrogate sequences).
    InString {
        for_key: bool,
        escape: bool,
        hex_rem: u8,
        cont: u8,
        lo: u8,
        hi: u8,
    },
    /// `lead_zero`: the integer part is exactly "0" so far (no further digit allowed).
    InNumber {
        need_digit: bool,
        seen_dot: bool,
        seen_exp: bool,
        exp_sign_ok: bool,
        lead_zero: bool,
    },
    InLiteral(&'static [u8], usize),
    AfterValue,
}

impl Default for JsonGrammar {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammar {
    pub fn new() -> Self {
        Self {
            stack: Vec::new(),
            state: State::ExpectValue,
            ws: 0,
            mask_cache: Default::default(),
            top_object: false,
        }
    }

    /// Grammar whose document must be a JSON object (OpenAI `json_object` mode): otherwise a
    /// model may answer with a bare number or string, which is valid JSON but not what clients
    /// parse.
    pub fn new_object() -> Self {
        Self {
            top_object: true,
            ..Self::new()
        }
    }

    pub fn is_complete(&self) -> bool {
        if !self.stack.is_empty() {
            return false;
        }
        matches!(self.state, State::AfterValue | State::InNumber { need_digit: false, .. })
    }

    /// Longest whitespace run here, also after the document: only the end of the reply is left then.
    fn max_ws(&self) -> usize {
        MAX_WS_BASE + MAX_WS_PER_LEVEL * self.stack.len()
    }

    fn step_ws(&mut self) -> bool {
        self.ws += 1;
        self.ws <= self.max_ws()
    }

    pub fn feed_byte(&mut self, b: u8) -> bool {
        // Roll back on rejection in O(1) without cloning `self.stack` (`step` performs at most
        // one push, pop, or top-element overwrite).
        let saved_len = self.stack.len();
        let saved_top = self.stack.last().copied();
        let saved_state = self.state;
        let saved_ws = self.ws;
        if self.step(b) {
            true
        } else {
            self.state = saved_state;
            self.ws = saved_ws;
            self.stack.truncate(saved_len);
            if self.stack.len() < saved_len {
                if let Some(top) = saved_top {
                    self.stack.push(top);
                }
            } else if let (Some(slot), Some(top)) = (self.stack.last_mut(), saved_top) {
                *slot = top;
            }
            false
        }
    }

    fn step(&mut self, b: u8) -> bool {
        match self.state {
            State::InString {
                for_key,
                escape,
                hex_rem,
                cont,
                lo,
                hi,
            } => {
                if cont > 0 {
                    if b < lo || b > hi {
                        return false;
                    }
                    self.state = State::InString {
                        for_key,
                        escape: false,
                        hex_rem: 0,
                        cont: cont - 1,
                        lo: 0x80,
                        hi: 0xBF,
                    };
                    return true;
                }
                if hex_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    self.state = State::InString {
                        for_key,
                        escape: false,
                        hex_rem: hex_rem - 1,
                        cont: 0,
                        lo: 0x80,
                        hi: 0xBF,
                    };
                    return true;
                }
                if escape {
                    if b == b'u' {
                        self.state = State::InString {
                            for_key,
                            escape: false,
                            hex_rem: 4,
                            cont: 0,
                            lo: 0x80,
                            hi: 0xBF,
                        };
                        return true;
                    }
                    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        self.state = State::InString {
                            for_key,
                            escape: false,
                            hex_rem: 0,
                            cont: 0,
                            lo: 0x80,
                            hi: 0xBF,
                        };
                        return true;
                    }
                    return false;
                }
                if b == b'\\' {
                    self.state = State::InString {
                        for_key,
                        escape: true,
                        hex_rem: 0,
                        cont: 0,
                        lo: 0x80,
                        hi: 0xBF,
                    };
                    return true;
                }
                if b == b'"' {
                    if for_key {
                        self.stack.push(Frame::ObjectColon);
                        self.state = State::AfterValue;
                    } else {
                        self.state = State::AfterValue;
                    }
                    return true;
                }
                if b < 0x80 {
                    return b >= 0x20;
                }
                // UTF-8 lead byte: number of continuation bytes and the range of the first one.
                let (n, lo, hi) = match b {
                    0xC2..=0xDF => (1, 0x80, 0xBF),
                    0xE0 => (2, 0xA0, 0xBF),
                    0xED => (2, 0x80, 0x9F),
                    0xE1..=0xEF => (2, 0x80, 0xBF),
                    0xF0 => (3, 0x90, 0xBF),
                    0xF1..=0xF3 => (3, 0x80, 0xBF),
                    0xF4 => (3, 0x80, 0x8F),
                    _ => return false,
                };
                self.state = State::InString {
                    for_key,
                    escape: false,
                    hex_rem: 0,
                    cont: n,
                    lo,
                    hi,
                };
                true
            }
            State::InLiteral(lit, idx) => {
                if b != lit[idx] {
                    return false;
                }
                if idx + 1 == lit.len() {
                    self.state = State::AfterValue;
                } else {
                    self.state = State::InLiteral(lit, idx + 1);
                }
                true
            }
            State::InNumber {
                need_digit,
                seen_dot,
                seen_exp,
                exp_sign_ok,
                lead_zero,
            } => {
                if b.is_ascii_digit() {
                    if lead_zero {
                        return false; // no leading zeros ("01")
                    }
                    // First integer digit (after '-'): a '0' must stand alone.
                    let first_int = need_digit && !seen_dot && !seen_exp;
                    self.state = State::InNumber {
                        need_digit: false,
                        seen_dot,
                        seen_exp,
                        exp_sign_ok: false,
                        lead_zero: first_int && b == b'0',
                    };
                    return true;
                }
                if !need_digit && !seen_dot && !seen_exp && b == b'.' {
                    self.state = State::InNumber {
                        need_digit: true,
                        seen_dot: true,
                        seen_exp: false,
                        exp_sign_ok: false,
                        lead_zero: false,
                    };
                    return true;
                }
                if !need_digit && !seen_exp && (b == b'e' || b == b'E') {
                    self.state = State::InNumber {
                        need_digit: true,
                        seen_dot,
                        seen_exp: true,
                        exp_sign_ok: true,
                        lead_zero: false,
                    };
                    return true;
                }
                if exp_sign_ok && (b == b'+' || b == b'-') {
                    self.state = State::InNumber {
                        need_digit: true,
                        seen_dot,
                        seen_exp,
                        exp_sign_ok: false,
                        lead_zero: false,
                    };
                    return true;
                }
                if need_digit {
                    return false;
                }
                // Number ended; transition to AfterValue and re-process `b`
                self.state = State::AfterValue;
                self.step(b)
            }
            State::ExpectValue => {
                if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                    return self.step_ws();
                }
                self.ws = 0;
                if self.top_object && self.stack.is_empty() && b != b'{' {
                    return false;
                }
                if let Some(&Frame::ArrayValueOrEnd) = self.stack.last() {
                    if b == b']' {
                        self.stack.pop();
                        self.state = State::AfterValue;
                        return true;
                    }
                    *self.stack.last_mut().unwrap() = Frame::ArrayCommaOrEnd;
                }
                match b {
                    // Nesting is capped: every step's token mask is keyed on (and rebuilt with copies of) the stack, so
                    // a reply that keeps opening brackets would make each step slower, under the engine lock.
                    b'{' | b'[' if self.stack.len() >= MAX_STACK => false,
                    b'{' => {
                        self.stack.push(Frame::ObjectKeyOrEnd);
                        self.state = State::AfterValue;
                        true
                    }
                    b'[' => {
                        self.stack.push(Frame::ArrayValueOrEnd);
                        self.state = State::ExpectValue;
                        true
                    }
                    b'"' => {
                        self.state = State::InString {
                            for_key: false,
                            escape: false,
                            hex_rem: 0,
                            cont: 0,
                            lo: 0x80,
                            hi: 0xBF,
                        };
                        true
                    }
                    b'-' => {
                        self.state = State::InNumber {
                            need_digit: true,
                            seen_dot: false,
                            seen_exp: false,
                            exp_sign_ok: false,
                            lead_zero: false,
                        };
                        true
                    }
                    b'0'..=b'9' => {
                        self.state = State::InNumber {
                            need_digit: false,
                            seen_dot: false,
                            seen_exp: false,
                            exp_sign_ok: false,
                            lead_zero: b == b'0',
                        };
                        true
                    }
                    b't' => {
                        self.state = State::InLiteral(b"true", 1);
                        true
                    }
                    b'f' => {
                        self.state = State::InLiteral(b"false", 1);
                        true
                    }
                    b'n' => {
                        self.state = State::InLiteral(b"null", 1);
                        true
                    }
                    _ => false,
                }
            }
            State::AfterValue => {
                if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                    return self.step_ws();
                }
                self.ws = 0;
                match self.stack.last().copied() {
                    None => false, // trailing non-whitespace garbage
                    Some(Frame::ObjectKeyOrEnd) => {
                        if b == b'}' {
                            self.stack.pop();
                            self.state = State::AfterValue;
                            true
                        } else if b == b'"' {
                            *self.stack.last_mut().unwrap() = Frame::ObjectCommaOrEnd;
                            self.state = State::InString {
                                for_key: true,
                                escape: false,
                                hex_rem: 0,
                                cont: 0,
                                lo: 0x80,
                                hi: 0xBF,
                            };
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ObjectKeyOnly) => {
                        if b == b'"' {
                            *self.stack.last_mut().unwrap() = Frame::ObjectCommaOrEnd;
                            self.state = State::InString {
                                for_key: true,
                                escape: false,
                                hex_rem: 0,
                                cont: 0,
                                lo: 0x80,
                                hi: 0xBF,
                            };
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ObjectColon) => {
                        if b == b':' {
                            self.stack.pop();
                            self.state = State::ExpectValue;
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ObjectCommaOrEnd) => {
                        if b == b'}' {
                            self.stack.pop();
                            self.state = State::AfterValue;
                            true
                        } else if b == b',' {
                            *self.stack.last_mut().unwrap() = Frame::ObjectKeyOnly;
                            self.state = State::AfterValue;
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ArrayCommaOrEnd) => {
                        if b == b']' {
                            self.stack.pop();
                            self.state = State::AfterValue;
                            true
                        } else if b == b',' {
                            self.state = State::ExpectValue;
                            true
                        } else {
                            false
                        }
                    }
                    Some(Frame::ArrayValueOrEnd) => false,
                }
            }
        }
    }

    pub fn mask_logits(&self, tok: &Tokenizer, logits: &mut [f32]) {
        let n = logits.len();
        let mut cache = self.mask_cache.borrow_mut();
        let words = n.div_ceil(64);
        match cache
            .iter()
            .position(|c| c.state == self.state && c.stack == self.stack && c.bits.len() == words)
        {
            Some(0) => {}
            Some(i) => {
                let e = cache.remove(i);
                cache.insert(0, e);
            }
            None => {
                let (bits, ws_led) = self.build_mask(tok, n);
                let e = MaskCache {
                    stack: self.stack.clone(),
                    state: self.state,
                    bits,
                    ws_led,
                };
                cache.insert(0, e);
                cache.truncate(MASK_CACHE_ENTRIES);
            }
        }
        let bits = &cache[0].bits;
        for (wi, &word) in bits.iter().enumerate() {
            let base = wi << 6;
            if word == u64::MAX {
                continue;
            }
            let end = (base + 64).min(n);
            if word == 0 {
                logits[base..end].fill(f32::NEG_INFINITY);
                continue;
            }
            let mut inv = !word;
            while inv != 0 {
                let b = inv.trailing_zeros() as usize;
                let idx = base + b;
                if idx >= end {
                    break;
                }
                logits[idx] = f32::NEG_INFINITY;
                inv &= inv - 1;
            }
        }
        let ws_left = self.max_ws().saturating_sub(self.ws);
        for &(id, lead) in &cache[0].ws_led {
            if lead > ws_left {
                logits[id as usize] = f32::NEG_INFINITY;
            }
        }
    }

    /// Allowed-token bitset for the current state over a vocabulary of `n` ids, before the whitespace limit, and the
    /// tokens which that limit concerns.
    pub(crate) fn build_mask(&self, tok: &Tokenizer, n: usize) -> (Vec<u64>, Vec<(u32, usize)>) {
        let mut bits = vec![0u64; n.div_ceil(64)];
        let mut ws_led = Vec::new();
        let complete = self.is_complete();
        let mut g = JsonGrammar {
            stack: Vec::with_capacity(self.stack.len() + 8),
            state: self.state,
            ws: 0,
            mask_cache: Default::default(),
            top_object: self.top_object,
        };
        let reset = |g: &mut JsonGrammar| {
            g.stack.clear();
            g.stack.extend_from_slice(&self.stack);
            g.state = self.state;
            g.ws = 0;
        };
        // First bytes the current state accepts: most tokens fail on their first byte outside
        // strings, which is then one table lookup instead of a state reset + step.
        let mut first_ok = [false; 256];
        for (b, ok) in first_ok.iter_mut().enumerate() {
            reset(&mut g);
            *ok = g.step(b as u8);
        }
        // Inside a string (no pending escape or UTF-8 sequence) an ASCII byte >= 0x20 other than '"'
        // and '\\' is accepted and leaves the state unchanged, so such tokens need no stepping.
        let plain_string = matches!(
            self.state,
            State::InString {
                escape: false,
                hex_rem: 0,
                cont: 0,
                ..
            }
        );
        // JSON whitespace that leaves the state unchanged here (between values), OR transitions
        // `InNumber { need_digit: false, .. }` into `AfterValue`: either way, leading whitespace
        // can be skipped and the first non-whitespace byte tested in O(1) (~40% of BPE tokens
        // start with ' ').
        let mut ws_noop = [false; 256];
        let mut has_ws_noop = false;
        for b in *b" \t\n\r" {
            reset(&mut g);
            if g.step(b) && g.state == self.state && g.stack == self.stack {
                ws_noop[b as usize] = true;
                has_ws_noop = true;
            }
        }
        let mut ws_to_after_ok = [false; 256];
        let mut has_ws_to_after = false;
        if !has_ws_noop && matches!(self.state, State::InNumber { need_digit: false, .. }) {
            has_ws_to_after = true;
            for (b, ok) in ws_to_after_ok.iter_mut().enumerate() {
                reset(&mut g);
                *ok = g.step(b' ') && g.step(b as u8);
            }
        }
        let (data, offs) = tok.token_bytes_table();
        let n_tab = n.min(offs.len().saturating_sub(1));
        if plain_string {
            // 0 = plain ASCII (>=0x20, not '"' or '\\'), 1 = non-ASCII (>=0x80), 2 = control/'"'/'\\'
            const PLAIN_CLASS: [u8; 256] = {
                let mut t = [0u8; 256];
                let mut b = 0usize;
                while b < 256 {
                    t[b] = if b < 0x20 || b == b'"' as usize || b == b'\\' as usize {
                        2
                    } else if b >= 0x80 {
                        1
                    } else {
                        0
                    };
                    b += 1;
                }
                t
            };
            // Inside a plain string (no pending escape / hex / UTF-8 continuation), any valid UTF-8
            // token without control chars (< 0x20), '"' or '\\' is accepted and leaves the state
            // unchanged — avoiding per-byte state-machine stepping on ~120k+ non-ASCII BPE tokens.
            for wi in 0..n_tab.div_ceil(64) {
                let base = wi << 6;
                let end = (base + 64).min(n_tab);
                let mut w = 0u64;
                for i in base..end {
                    let full = &data[offs[i] as usize..offs[i + 1] as usize];
                    let ok = if full.is_empty() || !first_ok[full[0] as usize] {
                        false
                    } else {
                        let mut cls = 0u8;
                        for &b in full {
                            cls |= PLAIN_CLASS[b as usize];
                        }
                        if cls == 0 || (cls == 1 && std::str::from_utf8(full).is_ok()) {
                            true
                        } else {
                            reset(&mut g);
                            full.iter().all(|&b| g.step(b))
                        }
                    };
                    if ok {
                        w |= 1u64 << (i & 63);
                    }
                }
                bits[wi] = w;
            }
        } else {
            for wi in 0..n_tab.div_ceil(64) {
                let base = wi << 6;
                let end = (base + 64).min(n_tab);
                let mut w = 0u64;
                for i in base..end {
                    let full = &data[offs[i] as usize..offs[i + 1] as usize];
                    if full.is_empty() {
                        continue;
                    }
                    let ok = if has_ws_noop {
                        let mut lead = 0usize;
                        while lead < full.len() && ws_noop[full[lead] as usize] {
                            lead += 1;
                        }
                        let bytes = &full[lead..];
                        if bytes.is_empty() {
                            true
                        } else if !first_ok[bytes[0] as usize] {
                            false
                        } else {
                            reset(&mut g);
                            bytes.iter().all(|&b| g.step(b))
                        }
                    } else if has_ws_to_after && matches!(full[0], b' ' | b'\t' | b'\n' | b'\r') {
                        let mut lead = 1usize;
                        while lead < full.len() && matches!(full[lead], b' ' | b'\t' | b'\n' | b'\r') {
                            lead += 1;
                        }
                        let bytes = &full[lead..];
                        if bytes.is_empty() {
                            true
                        } else if !ws_to_after_ok[bytes[0] as usize] {
                            false
                        } else {
                            reset(&mut g);
                            full.iter().all(|&b| g.step(b))
                        }
                    } else if !first_ok[full[0] as usize] {
                        false
                    } else {
                        reset(&mut g);
                        full.iter().all(|&b| g.step(b))
                    };
                    if ok {
                        w |= 1u64 << (i & 63);
                        let lead = full.iter().take_while(|b| b" \t\n\r".contains(b)).count();
                        if lead > 0 {
                            ws_led.push((i as u32, lead));
                        }
                    }
                }
                bits[wi] = w;
            }
        }
        // End-of-generation tokens: allowed exactly when the document is complete (set once here
        // instead of a hash lookup per vocabulary entry).
        for id in tok.eog_ids() {
            let i = id as usize;
            if i < n {
                if complete {
                    bits[i >> 6] |= 1u64 << (i & 63);
                } else {
                    bits[i >> 6] &= !(1u64 << (i & 63));
                }
            }
        }
        (bits, ws_led)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn object_mode_rejects_bare_values_at_top_level() {
        let feed = |g: &mut super::JsonGrammar, s: &str| s.bytes().all(|b| g.feed_byte(b));
        let mut g = super::JsonGrammar::new_object();
        assert!(!feed(&mut g, "1.1"), "a bare number is not an object");
        let mut g = super::JsonGrammar::new_object();
        assert!(!feed(&mut g, "[1]"));
        let mut g = super::JsonGrammar::new_object();
        assert!(feed(&mut g, "  {\"a\": [1, {\"b\": 2}], \"c\": \"d\"}") && g.is_complete());
        // Nested values may be anything; only the document itself must be an object.
        let mut g = super::JsonGrammar::new();
        assert!(feed(&mut g, "1.1"));
    }

    use super::JsonGrammar;

    fn accepts(doc: &[u8]) -> bool {
        let mut g = JsonGrammar::new();
        doc.iter().all(|&b| g.feed_byte(b)) && g.is_complete()
    }

    #[test]
    fn nesting_is_capped() {
        let deep = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        assert!(accepts(deep(100).as_bytes()));
        assert!(!accepts(deep(200).as_bytes()));
    }

    #[test]
    fn json_valid_documents() {
        for d in [
            &b"{\"a\": [1, -0.5, 0, -0, 10, 1e5, 2E-3, true, false, null], \"b\": {}}"[..],
            b"\"\\u00e9\\n\"",
            "\"caf\u{e9} \u{65e5}\u{672c} \u{1f600}\"".as_bytes(),
            b" \t\r\n[ ]",
        ] {
            assert!(accepts(d), "rejected {:?}", String::from_utf8_lossy(d));
        }
    }

    #[test]
    fn json_invalid_documents() {
        for d in [
            &b"01"[..],
            b"-01",
            b"[00]",
            b"\x0c{}",
            b"[1,\x0c2]",
            b"\"\xff\"",
            b"\"\xc0\xaf\"",     // overlong '/'
            b"\"\xed\xa0\x80\"", // UTF-16 surrogate
            b"\"\xe2\x82\"",     // truncated sequence
            b"\"\x80\"",         // stray continuation byte
        ] {
            assert!(!accepts(d), "accepted {:?}", d);
        }
    }

    /// `[[..0..]]` with `depth` levels, one bracket per line and `indent` spaces per level.
    fn pretty(depth: usize, indent: usize) -> String {
        let line = |level: usize, s: &str| format!("\r\n{}{s}", " ".repeat(level * indent));
        let open: String = (0..depth).map(|l| line(l, "[")).collect();
        let close: String = (0..depth).rev().map(|l| line(l, "]")).collect();
        format!("{open}{}{close}", line(depth, "0"))
    }

    #[test]
    fn whitespace_between_tokens_is_limited() {
        let mut g = JsonGrammar::new_object();
        assert_eq!((0..1000).take_while(|_| g.feed_byte(b'\n')).count(), super::MAX_WS_BASE);
        assert!(!g.clone().feed_byte(b' '), "a clone keeps the count");
        assert!(g.feed_byte(b'{'), "the document can still start");
        assert!(
            g.feed_byte(b' '),
            "a rejected byte leaves the grammar usable, a token starts a new run"
        );

        for indent in [2, 4] {
            assert!(accepts(pretty(16, indent).as_bytes()));
            assert!(accepts(pretty(100, indent).as_bytes()));
        }
        let long = " ".repeat(1000);
        assert!(accepts(format!("{{\"a{long}\": \"{long}\"}}").as_bytes()));
        assert!(!accepts(format!("{{}}{long}").as_bytes()), "also after the document");
        assert!(!accepts(format!("[1{long}]").as_bytes()));
    }

    /// Tokenizer with these tokens (U+2581 stands for a space); token 0 ends the generation.
    fn tokenizer(tokens: &[&str]) -> super::Tokenizer {
        fn s(out: &mut Vec<u8>, t: &str) {
            out.extend((t.len() as u64).to_le_bytes());
            out.extend(t.as_bytes());
        }
        let (u32_type, string, array) = (4u32, 8u32, 9u32);
        let mut f = b"GGUF".to_vec();
        f.extend(3u32.to_le_bytes());
        f.extend(0u64.to_le_bytes());
        f.extend(2u64.to_le_bytes());
        s(&mut f, "tokenizer.ggml.tokens");
        f.extend(array.to_le_bytes());
        f.extend(string.to_le_bytes());
        f.extend((tokens.len() as u64).to_le_bytes());
        tokens.iter().for_each(|t| s(&mut f, t));
        s(&mut f, "tokenizer.ggml.eos_token_id");
        f.extend(u32_type.to_le_bytes());
        f.extend(0u32.to_le_bytes());
        let p = std::env::temp_dir().join(format!("ocak-grammar-{}.gguf", std::process::id()));
        std::fs::write(&p, f).unwrap();
        let tok = super::Tokenizer::from_gguf(&ocak_gguf::GgufFile::open(&p).unwrap()).unwrap();
        std::fs::remove_file(&p).unwrap();
        tok
    }

    /// The token mask agrees with feeding the bytes, at every whitespace count and with a warm cache.
    #[test]
    fn mask_applies_the_whitespace_limit() {
        let run = |n: usize| "\u{2581}".repeat(n);
        let toks: Vec<String> = [1, 2, 7, 20, 21, 24, 25, 40]
            .iter()
            .flat_map(|&n| ["", "{", "}", "\"", "1", ",", "]"].map(|end| run(n) + end))
            .chain(["</s>", "{", "}", "[", "]", "\"", ":", ",", "1", "\n", "a"].map(String::from))
            .chain([format!("{{{}\"", run(24)), format!("{{{}\"", run(25))])
            .collect();
        let mut toks: Vec<&str> = toks.iter().map(String::as_str).collect();
        toks.sort_by_key(|t| *t != "</s>");
        let tok = tokenizer(&toks);
        for prefix in ["", "{", "{\"a\"", "{\"a\":", "{\"a\": [", "{\"a\": [1", "{\"a\": [1,", "{\"a", "{}"] {
            let mut g = JsonGrammar::new_object();
            assert!(prefix.bytes().all(|b| g.feed_byte(b)));
            loop {
                let mut logits = vec![0.0; toks.len()];
                g.mask_logits(&tok, &mut logits);
                assert!(logits.contains(&0.0), "nothing allowed after {prefix:?} + {} spaces", g.ws);
                for (i, &l) in logits.iter().enumerate().skip(1) {
                    let mut fed = g.clone();
                    let ok = tok.token_bytes_ref(i as u32).iter().all(|&b| fed.feed_byte(b));
                    assert_eq!(l == 0.0, ok, "{:?} after {prefix:?} + {} spaces", toks[i], g.ws);
                }
                assert_eq!(logits[0] == 0.0, g.is_complete());
                if prefix == "{\"a" || !g.feed_byte(b' ') {
                    break;
                }
            }
        }
    }
}
