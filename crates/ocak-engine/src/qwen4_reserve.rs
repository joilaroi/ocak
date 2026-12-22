//! Optional lower bound on existing Qwen4 Vulkan planning margins, in bytes.
//! This is an estimate, not a physical allocation. Keep generic Vulkan overrides separate.
const KEY: &str = "OCAK_QWEN4_VRAM_RESERVE_MB";
const MIB: u64 = 1 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Reserve(pub(crate) u64);

impl Reserve {
    pub(crate) fn read() -> Result<Self, String> {
        match std::env::var(KEY) {
            Ok(s) => Self::parse(&s),
            Err(std::env::VarError::NotPresent) => Ok(Self::default()),
            Err(_) => Err(format!("{KEY} is not valid Unicode")),
        }
    }

    fn parse(value: &str) -> Result<Self, String> {
        let s = value.trim();
        if s.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(n) = s.parse::<u32>() {
                return Ok(Self(u64::from(n) * MIB));
            }
        }
        Err(format!("{KEY} must be an unsigned integer in MiB (0..4294967295)"))
    }

    pub(crate) fn margin(self, original: u64) -> u64 {
        original.max(self.0)
    }

    pub(crate) fn fits(self, free: u64, need: u64, original: u64) -> bool {
        need.checked_add(self.margin(original)).is_some_and(|required| free >= required)
    }

    pub(crate) fn kv_budget(self, original: u64, free: u64, weights: u64) -> u64 {
        original.min(free.saturating_sub(weights).saturating_sub(self.0))
    }

    pub(crate) fn after_replan(free: u64, held: u64, target: u64) -> u64 {
        free.saturating_add(held).saturating_sub(target)
    }

    pub(crate) fn live_budget(self, held: u64, free: u64) -> u64 {
        held.saturating_add(free).saturating_sub(self.margin(512 * MIB))
    }

    /// The heap-only estimate has a separate desktop allowance. The caller has deducted it already.
    pub(crate) fn experts(self, available: u64, fixed: u64, cap: usize, page: u64, manual: Option<u64>, heap: bool) -> u64 {
        let pages = (cap as u64).div_ceil(16) + 1;
        available
            .saturating_sub(fixed)
            .saturating_sub(pages.saturating_mul(page))
            .saturating_sub(self.margin(if heap { 256 * MIB } else { 512 * MIB }))
            .min(manual.unwrap_or(u64::MAX))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_mib() {
        assert_eq!(Reserve::parse(" 1024 ").unwrap().0, 1024 * MIB);
        assert_eq!(Reserve::parse("0").unwrap(), Reserve::default());
        for v in ["", "-1", "1.5", "+42", "3GiB", "4294967296"] {
            assert!(Reserve::parse(v).is_err());
        }
    }

    #[test]
    fn existing_guards_are_floors() {
        for n in [96, 256, 512, 768] {
            assert_eq!(Reserve::default().margin(n * MIB), n * MIB);
            assert_eq!(Reserve(64 * MIB).margin(n * MIB), n * MIB);
            assert_eq!(Reserve(1024 * MIB).margin(n * MIB), 1024 * MIB);
        }
    }

    #[test]
    fn reserve_caps_manual_and_auto() {
        let r = Reserve(1024 * MIB);
        let limit = Some(2304 * MIB);
        assert_eq!(r.experts(8000 * MIB, 4096 * MIB, 1584, MIB, limit, false), 2304 * MIB);
        assert_eq!(r.experts(6000 * MIB, 4096 * MIB, 1584, MIB, limit, false), 780 * MIB);
        assert_eq!(r.experts(6000 * MIB, 4096 * MIB, 1585, MIB, None, false), 779 * MIB);
        assert_eq!(Reserve(128 * MIB).experts(5232 * MIB, 4096 * MIB, 1584, MIB, None, true), 780 * MIB);
        assert_eq!(r.experts(100 * MIB, 4096 * MIB, 1584, MIB, limit, false), 0);
    }

    #[test]
    fn kv_budget_and_net_moves() {
        let r = Reserve(1024 * MIB);
        assert_eq!(r.kv_budget(2232 * MIB, 7000 * MIB, 4000 * MIB), 1976 * MIB);
        assert_eq!(r.kv_budget(1500 * MIB, 7000 * MIB, 4000 * MIB), 1500 * MIB);
        assert_eq!(r.kv_budget(512 * MIB, 4500 * MIB, 4000 * MIB), 0);
        assert_eq!(Reserve::after_replan(400 * MIB, 800 * MIB, 600 * MIB), 600 * MIB);
        assert_eq!(Reserve::after_replan(400 * MIB, 600 * MIB, 800 * MIB), 200 * MIB);
        assert_eq!(Reserve::after_replan(400 * MIB, 0, 800 * MIB), 0);
    }

    #[test]
    fn slots_growth_and_restore() {
        let r = Reserve(1024 * MIB);
        assert!(Reserve::default().fits(1024 * MIB, 512 * MIB, 256 * MIB));
        assert!(!r.fits(1024 * MIB, 512 * MIB, 256 * MIB));
        assert!(r.fits(1536 * MIB, 512 * MIB, 256 * MIB));
        assert!(!r.fits(1536 * MIB - 1, 512 * MIB, 96 * MIB));
        assert!(!r.fits(u64::MAX, u64::MAX, 96 * MIB));
        assert_eq!(r.live_budget(2048 * MIB, 256 * MIB), 1280 * MIB);
        assert_eq!(r.live_budget(0, 256 * MIB), 0);
    }
}
