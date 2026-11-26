//! Live frame-stall detector (`VICTORY_STALL_DUMP_SECS=<secs>`).
//!
//! Polls the GPU frame counter and, once a frame stops advancing for at least
//! `VICTORY_STALL_DUMP_SECS` seconds, appends a timestamped diagnostic dump
//! (frame/GPU summary, non-blocking DirectStorage queue state, and unwound
//! thread stacks) to `stall-dump.log` and flushed `stderr`.

#[cfg(windows)]
pub fn start(cfg: &victory_core::Config) {
    use std::io::Write;
    let secs: u64 = std::env::var("VICTORY_STALL_DUMP_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    if secs == 0 {
        return;
    }
    let threshold = std::time::Duration::from_secs(secs);
    let log_path = cfg.cache_dir.join("stall-dump.log");
    let _ = std::thread::Builder::new()
        .name("victory-stallwatch".into())
        .spawn(move || {
            let started = std::time::Instant::now();
            let (mut last_frame, _, mut last_finished) = victory_hle::stall_progress();
            let mut last_change = std::time::Instant::now();
            let mut last_dump: Option<std::time::Instant> = None;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                if victory_loader::is_exiting() {
                    break;
                }
                let (frame, submitted, finished) = victory_hle::stall_progress();
                let gpu_pending_stalled = submitted > finished && finished == last_finished;
                if (frame != last_frame || finished != last_finished) && !gpu_pending_stalled {
                    last_frame = frame;
                    last_finished = finished;
                    last_change = std::time::Instant::now();
                    last_dump = None;
                    continue;
                }
                if finished != last_finished {
                    last_finished = finished;
                    last_change = std::time::Instant::now();
                    last_dump = None;
                    continue;
                }
                let stalled = last_change.elapsed();
                if stalled < threshold {
                    continue;
                }
                if last_dump.is_some_and(|d| d.elapsed() < threshold) {
                    continue;
                }
                last_dump = Some(std::time::Instant::now());
                let (_, gpu_summary) = victory_hle::current_frame_and_summary();
                let ds = victory_hle::modules::dstorage::debug_summary();
                let stacks = victory_loader::format_stacks(64);
                let report = format!(
                    "\n=== STALL DUMP uptime={:.1}s stalled={:.1}s frame={frame} submitted={submitted} finished={finished} ===\n{gpu_summary}\n{ds}\n{stacks}=== END STALL DUMP ===\n",
                    started.elapsed().as_secs_f64(),
                    stalled.as_secs_f64(),
                );
                let mut stderr = std::io::stderr();
                let _ = stderr.write_all(report.as_bytes());
                let _ = stderr.flush();
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&log_path)
                {
                    let _ = file.write_all(report.as_bytes());
                    let _ = file.flush();
                }
            }
        });
}

#[cfg(not(windows))]
pub fn start(_cfg: &victory_core::Config) {}
