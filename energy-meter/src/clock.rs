//! Time sources, injectable so every window, rate limit and lease expiry test is deterministic.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub trait Clock: Send + Sync {
    /// Monotonic nanoseconds. Durations (`wall_s`) come from this, never from the wall clock.
    fn mono_ns(&self) -> u64;
    /// Wall-clock nanoseconds since the Unix epoch. Only for labelling a window and for lease validity.
    fn unix_ns(&self) -> u64;
}

pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    pub fn new() -> SystemClock {
        SystemClock { origin: Instant::now() }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for SystemClock {
    fn mono_ns(&self) -> u64 {
        self.origin.elapsed().as_nanos() as u64
    }

    fn unix_ns(&self) -> u64 {
        SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
    }
}

/// A clock that only moves when told to. Clones share the same time.
#[derive(Clone, Debug)]
pub struct FakeClock {
    mono: Arc<AtomicU64>,
    unix_base: u64,
}

impl FakeClock {
    pub fn new(unix_base_ns: u64) -> FakeClock {
        FakeClock { mono: Arc::new(AtomicU64::new(0)), unix_base: unix_base_ns }
    }

    pub fn advance_ns(&self, ns: u64) {
        self.mono.fetch_add(ns, Ordering::SeqCst);
    }

    pub fn advance_s(&self, s: f64) {
        self.advance_ns((s * 1e9).round() as u64);
    }
}

impl Clock for FakeClock {
    fn mono_ns(&self) -> u64 {
        self.mono.load(Ordering::SeqCst)
    }

    fn unix_ns(&self) -> u64 {
        self.unix_base + self.mono.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_clock_moves_only_when_told_and_clones_share() {
        let c = FakeClock::new(1_000);
        let d = c.clone();
        assert_eq!((c.mono_ns(), c.unix_ns()), (0, 1_000));
        d.advance_s(1.5);
        assert_eq!((c.mono_ns(), c.unix_ns()), (1_500_000_000, 1_500_001_000));
    }

    #[test]
    fn system_clock_is_monotonic() {
        let c = SystemClock::new();
        let a = c.mono_ns();
        let b = c.mono_ns();
        assert!(b >= a);
        assert!(c.unix_ns() > 1_600_000_000_000_000_000);
    }
}
