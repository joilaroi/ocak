//! Byte envelope for independent staging buffers, in allocator order.
pub(crate) fn stage_bytes<const N: usize>(maxima: [u64; N]) -> Option<u64> {
    maxima.into_iter().try_fold(0u64, |sum, n| sum.checked_add(n.max(16)))
}

/// Fixed-capacity admission. Zero expert budget is legal only if the base fits.
pub(crate) fn remaining(free: u64, costs: &[u64], pages: u64, page_bytes: u64) -> Option<u64> {
    let after_pages = free.checked_sub(pages.checked_mul(page_bytes)?)?;
    costs.iter().try_fold(after_pages, |left, &n| left.checked_sub(n))
}

#[test]
fn staging_and_admission() {
    // Layer totals 144 and 160, but the maxima live on different layers.
    let a = [96u64, 16, 32];
    let b = [16u64, 80, 64];
    let peaks: [u64; 3] = std::array::from_fn(|i| a[i].max(b[i]));
    assert_eq!(stage_bytes(peaks), Some(240));
    assert_eq!(stage_bytes([1, 2, 0]), Some(48));
    assert_eq!(stage_bytes([u64::MAX, 1]), None);
    assert_eq!(remaining(300, &[240, 24], 18, 2), Some(0));
    assert_eq!(remaining(299, &[240, 24], 18, 2), None);
    assert_eq!(remaining(301, &[240, 24], 18, 2), Some(1));
    assert_eq!(remaining(u64::MAX, &[], 2, u64::MAX), None);
}
