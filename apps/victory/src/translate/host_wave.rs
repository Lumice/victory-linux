//! Host-fact overrides (`VICTORY_HOST_WAVE` / `VICTORY_HOST_MAX_WAVE` and
//! `VICTORY_VIEW_LIMIT`) shared by `translate` and `translate --warm` so
//! offline shader translation and cache warming produce the same
//! [`victory_shader::emit::translation_fingerprint`] as a live GPU run.

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HostOverrides {
    pub(crate) host_wave: Option<u32>,
    pub(crate) view_limit: Option<u32>,
}

fn parse_u32(name: &str, raw: Option<&str>, mut warn: impl FnMut(String)) -> Option<u32> {
    let raw = raw?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<u32>() {
        Ok(n) => Some(n),
        Err(_) => {
            warn(format!(
                "ignoring invalid {name}={raw:?} (expected unsigned integer)"
            ));
            None
        }
    }
}

/// Resolve both host-wave spellings once, before dispatching either translate
/// mode (`VICTORY_HOST_WAVE` takes precedence over `VICTORY_HOST_MAX_WAVE`).
pub(crate) fn select_wave(
    wave: Option<&str>,
    alias: Option<&str>,
    mut warn: impl FnMut(String),
) -> Option<u32> {
    let wave = parse_u32("VICTORY_HOST_WAVE", wave, &mut warn);
    let alias = parse_u32("VICTORY_HOST_MAX_WAVE", alias, &mut warn);
    if let Some(alias) = alias {
        match wave {
            Some(wave) if wave != alias => warn(format!(
                "using VICTORY_HOST_WAVE={wave} over VICTORY_HOST_MAX_WAVE={alias}"
            )),
            None => warn(format!(
                "using VICTORY_HOST_MAX_WAVE={alias} (alias for VICTORY_HOST_WAVE)"
            )),
            _ => {}
        }
    }
    wave.or(alias)
}

/// Resolve `VICTORY_VIEW_LIMIT` (the null slot index `views - 1` at the end of
/// the host view heap, e.g. `999999` on NVIDIA / vkd3d-proton).
pub(crate) fn select_view_limit(
    view_limit: Option<&str>,
    warn: impl FnMut(String),
) -> Option<u32> {
    parse_u32("VICTORY_VIEW_LIMIT", view_limit, warn)
}

impl HostOverrides {
    pub(crate) fn from_env(mut warn: impl FnMut(String)) -> Self {
        let host_wave = select_wave(
            std::env::var("VICTORY_HOST_WAVE").ok().as_deref(),
            std::env::var("VICTORY_HOST_MAX_WAVE").ok().as_deref(),
            &mut warn,
        );
        let view_limit = select_view_limit(
            std::env::var("VICTORY_VIEW_LIMIT").ok().as_deref(),
            &mut warn,
        );
        Self {
            host_wave,
            view_limit,
        }
    }

    /// Applies the overrides to `victory_shader::emit` so shader lowering and
    /// `translation_fingerprint()` match a live GPU run with the same host facts.
    pub(crate) fn apply(self) {
        if let Some(n) = self.view_limit {
            victory_shader::emit::set_view_heap_limit(n);
        }
        if let Some(n) = self.host_wave {
            victory_shader::emit::set_host_max_wave(n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_wave_honors_both_names_precedence_and_trimming() {
        for (preferred, alias, expected) in [
            (None, None, None),
            (Some("32"), None, Some(32)),
            (None, Some("32"), Some(32)),
            (Some(" 32 "), None, Some(32)),
            (Some("32"), Some("64"), Some(32)),
            (Some("bad"), Some("48"), Some(48)),
            (Some("0"), Some("64"), Some(0)),
            (None, Some("0"), Some(0)),
            (Some("bad"), Some("-1"), None),
        ] {
            assert_eq!(
                select_wave(preferred, alias, |_| {}),
                expected,
                "{preferred:?} / {alias:?}"
            );
        }
    }

    #[test]
    fn select_wave_reports_alias_and_conflict() {
        for (preferred, alias, expected) in [
            (
                None,
                Some("32"),
                Some("using VICTORY_HOST_MAX_WAVE=32 (alias for VICTORY_HOST_WAVE)"),
            ),
            (
                Some("32"),
                Some("64"),
                Some("using VICTORY_HOST_WAVE=32 over VICTORY_HOST_MAX_WAVE=64"),
            ),
            (Some("32"), Some("32"), None),
            (None, None, None),
        ] {
            let mut notices = Vec::new();
            let _ = select_wave(preferred, alias, |msg| notices.push(msg));
            assert_eq!(notices.first().map(String::as_str), expected);
        }
    }

    #[test]
    fn select_view_limit_trims_and_rejects_invalid() {
        assert_eq!(select_view_limit(None, |_| {}), None);
        assert_eq!(select_view_limit(Some("  "), |_| {}), None);
        assert_eq!(select_view_limit(Some(" 999999 "), |_| {}), Some(999_999));
        let mut warned = false;
        assert_eq!(
            select_view_limit(Some("not-a-num"), |_| warned = true),
            None
        );
        assert!(warned);
    }

    #[test]
    fn apply_matches_live_gpu_translation_fingerprint() {
        victory_shader::emit::set_host_max_wave(0);
        victory_shader::emit::set_view_heap_limit(0);
        let default_fp = victory_shader::emit::translation_fingerprint();

        HostOverrides {
            host_wave: Some(32),
            view_limit: Some(999_999),
        }
        .apply();
        let warm_fp = victory_shader::emit::translation_fingerprint();
        assert_ne!(warm_fp, default_fp);

        victory_shader::emit::set_host_max_wave(32);
        victory_shader::emit::set_view_heap_limit(999_999);
        let live_fp = victory_shader::emit::translation_fingerprint();
        assert_eq!(warm_fp, live_fp);

        victory_shader::emit::set_host_max_wave(0);
        victory_shader::emit::set_view_heap_limit(0);
    }
}
