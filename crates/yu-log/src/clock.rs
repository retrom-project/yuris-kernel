//! Monotonic clock compatible with both native targets and `wasm32-unknown-unknown`.

#[cfg(not(target_arch = "wasm32"))]
pub use std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
pub fn set_now_ms(_ms: f64) {}

#[cfg(not(target_arch = "wasm32"))]
pub fn now_ms() -> u64 {
    0
}

#[cfg(target_arch = "wasm32")]
mod wasm_clock {
    use std::ops::{Add, Sub};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;

    static NOW_US: AtomicU64 = AtomicU64::new(0);
    static LIVE_CLOCK_FN: AtomicUsize = AtomicUsize::new(0);

    pub fn set_live_clock_us(f: fn() -> u64) {
        LIVE_CLOCK_FN.store(f as usize, Ordering::Relaxed);
    }

    fn read_now_us() -> u64 {
        let ptr = LIVE_CLOCK_FN.load(Ordering::Relaxed);
        if ptr != 0 {
            let f: fn() -> u64 = unsafe { core::mem::transmute(ptr) };
            let live = f();
            if live > 0 {
                let mut prev = NOW_US.load(Ordering::Relaxed);
                while live > prev {
                    match NOW_US.compare_exchange_weak(
                        prev,
                        live,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => return live,
                        Err(actual) => prev = actual,
                    }
                }
                return prev.max(live);
            }
        }
        NOW_US.load(Ordering::Relaxed)
    }

    pub fn set_now_ms(ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let us = (ms * 1000.0) as u64;
        let mut prev = NOW_US.load(Ordering::Relaxed);
        while us > prev {
            match NOW_US.compare_exchange_weak(prev, us, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(actual) => prev = actual,
            }
        }
    }

    pub fn now_ms() -> u64 {
        read_now_us() / 1000
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Instant(u64);

    impl Instant {
        pub fn now() -> Self {
            Self(read_now_us())
        }

        pub fn elapsed(&self) -> Duration {
            Self::now().saturating_duration_since(*self)
        }

        pub fn duration_since(&self, earlier: Instant) -> Duration {
            self.saturating_duration_since(earlier)
        }

        pub fn saturating_duration_since(&self, earlier: Instant) -> Duration {
            Duration::from_micros(self.0.saturating_sub(earlier.0))
        }

        pub fn checked_sub(&self, duration: Duration) -> Option<Instant> {
            let delta = u64::try_from(duration.as_micros()).ok()?;
            self.0.checked_sub(delta).map(Instant)
        }
    }

    impl Add<Duration> for Instant {
        type Output = Instant;

        fn add(self, rhs: Duration) -> Instant {
            let delta = u64::try_from(rhs.as_micros()).unwrap_or(u64::MAX);
            Instant(self.0.saturating_add(delta))
        }
    }

    impl Sub<Duration> for Instant {
        type Output = Instant;

        fn sub(self, rhs: Duration) -> Instant {
            let delta = u64::try_from(rhs.as_micros()).unwrap_or(u64::MAX);
            Instant(self.0.saturating_sub(delta))
        }
    }

    impl Sub<Instant> for Instant {
        type Output = Duration;

        fn sub(self, rhs: Instant) -> Duration {
            self.saturating_duration_since(rhs)
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_clock::{now_ms, set_live_clock_us, set_now_ms, Instant};

#[cfg(not(target_arch = "wasm32"))]
pub fn set_live_clock_us(_f: fn() -> u64) {}
