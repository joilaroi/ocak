//! Only accepted queue submissions can be dependencies. No host-signalled holes.
#[derive(Default)]
pub(crate) struct Ring {
    release: [u64; 2],
    copies: [u64; 2],
    pub last_copy: u64,
    pub pending: Option<[u64; 4]>,
}

impl Ring {
    pub fn dependency(&self, bank: usize, submitted: u64) -> Option<u64> {
        let wait = *self.release.get(bank)?;
        (self.copies[bank] == 0 && wait <= submitted).then_some(wait)
    }

    pub fn issued(&mut self, bank: usize, copy: u64) {
        self.last_copy = copy;
        self.copies[bank] = copy;
    }

    pub fn consume(&mut self, bank: usize, submitted: u64) -> Option<[u64; 4]> {
        let copy = *self.copies.get(bank)?;
        let wait = self.release[bank];
        if copy == 0 || self.pending.is_some() || wait > submitted { return None; }
        let release = submitted.checked_add(1)?;
        let dep = [bank as u64, wait, copy, release];
        self.pending = Some(dep);
        self.release[bank] = release;
        self.copies[bank] = 0;
        Some(dep)
    }

    pub fn all_consumed(&self) -> bool { self.copies == [0, 0] }
}

#[test]
fn pe_bank_requires_submission() {
    let mut r = Ring::default();
    assert_eq!(r.dependency(2, 0), None);
    r.issued(0, 7);
    r.issued(1, 8);
    assert_eq!(r.dependency(0, 0), None);
    assert_eq!(r.consume(0, u64::MAX), None);
    assert_eq!(r.consume(0, 0), Some([0, 0, 7, 1]));
    assert_eq!(r.consume(1, 0), None);
    r.pending.take();
    assert_eq!(r.dependency(0, 0), None);
    assert_eq!(r.dependency(0, 1), Some(1));
    r.issued(0, 12);
    assert_eq!(r.consume(1, 1), Some([1, 0, 8, 2]));
    r.pending.take();
    assert_eq!(r.consume(0, 2), Some([0, 1, 12, 3]));
    assert!(r.all_consumed());
    assert_eq!(r.last_copy, 12);
}
