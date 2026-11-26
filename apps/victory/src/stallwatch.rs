//! Release-build frame-stall watchdog (`VICTORY_STALL_DUMP_SECS=<secs>`).
//!
//! Polls [`victory_hle::presented_frames`] once per second. While frames keep
//! presenting, the watchdog stays inert. When the presented-frame counter
//! stops advancing for at least `VICTORY_STALL_DUMP_SECS` seconds, it dumps
//! every other thread's unwound stack once to raw stderr (and `stall-dump.log`
//! in `cfg.cache_dir`) without allocating from the process heap or taking
//! Rust's `StderrLock`. If frames later resume, it rearms for a future stall.

#[cfg(any(windows, test))]
use std::time::{Duration, Instant};

/// State machine tracking whether frames have stalled long enough to dump once.
#[cfg(any(windows, test))]
struct StallState {
    threshold: Duration,
    last_frame: u64,
    last_change: Instant,
    dumped: bool,
}

#[cfg(any(windows, test))]
impl StallState {
    fn new(threshold: Duration, initial_frame: u64, now: Instant) -> Self {
        Self {
            threshold,
            last_frame: initial_frame,
            last_change: now,
            dumped: false,
        }
    }

    /// Updates the tracker with the current presented-frame count and returns
    /// `Some(stalled_duration)` once per stall episode once `threshold` elapses.
    fn poll(&mut self, frame: u64, now: Instant) -> Option<Duration> {
        if frame != self.last_frame {
            self.last_frame = frame;
            self.last_change = now;
            self.dumped = false;
            return None;
        }
        if self.dumped {
            return None;
        }
        let stalled = now.saturating_duration_since(self.last_change);
        if stalled >= self.threshold {
            self.dumped = true;
            Some(stalled)
        } else {
            None
        }
    }
}

#[cfg(windows)]
pub fn start(cfg: &victory_core::Config) {
    let secs: u64 = std::env::var("VICTORY_STALL_DUMP_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    if secs == 0 {
        return;
    }
    let threshold = Duration::from_secs(secs);
    let log_path = cfg.cache_dir.join("stall-dump.log");
    let Some(mut dumper) = victory_loader::StallDumper::new(Some(&log_path)) else {
        eprintln!("stall watch    failed to allocate scratch buffers; disabled");
        return;
    };
    println!(
        "stall watch    VICTORY_STALL_DUMP_SECS={secs} (log {})",
        log_path.display()
    );
    let _ = std::thread::Builder::new()
        .name("victory-stallwatch".into())
        .spawn(move || {
            let started = Instant::now();
            let mut state = StallState::new(threshold, victory_hle::presented_frames(), started);
            loop {
                std::thread::sleep(Duration::from_secs(1));
                if victory_loader::is_exiting() {
                    break;
                }
                let now = Instant::now();
                let frame = victory_hle::presented_frames();
                if let Some(stalled) = state.poll(frame, now) {
                    dumper.dump(now.saturating_duration_since(started), stalled, frame);
                }
            }
        });
}

#[cfg(not(windows))]
pub fn start(_cfg: &victory_core::Config) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stall_state_stays_inert_while_presenting_dumps_once_and_rearms() {
        let t0 = Instant::now();
        let mut s = StallState::new(Duration::from_secs(20), 0, t0);

        // Advancing frames keeps the watchdog inert indefinitely.
        assert_eq!(s.poll(1, t0 + Duration::from_secs(10)), None);
        assert_eq!(s.poll(2, t0 + Duration::from_secs(25)), None);
        assert_eq!(s.poll(2, t0 + Duration::from_secs(44)), None);

        // Stalled for 20 s at frame 2 -> dumps exactly once.
        assert_eq!(
            s.poll(2, t0 + Duration::from_secs(45)),
            Some(Duration::from_secs(20))
        );
        assert_eq!(s.poll(2, t0 + Duration::from_secs(65)), None);
        assert_eq!(s.poll(2, t0 + Duration::from_secs(120)), None);

        // Frames resume -> rearms for a future stall.
        assert_eq!(s.poll(3, t0 + Duration::from_secs(121)), None);
        assert_eq!(s.poll(3, t0 + Duration::from_secs(140)), None);
        assert_eq!(
            s.poll(3, t0 + Duration::from_secs(141)),
            Some(Duration::from_secs(20))
        );
        assert_eq!(s.poll(3, t0 + Duration::from_secs(200)), None);
    }
}
