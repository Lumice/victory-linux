//! Pure byte-mask word packing and folding for `VICTORY_MASKED_PATCH`
//! (`shadow::Shadow::merge_under_writes`, `host::MASKED_PATCH`). Kept apart
//! from D3D12 so the byte logic can be unit-tested on the host without a GPU.

/// One dword of a masked patch: its byte offset in the copy (a multiple of 4),
/// the bytes it sets (a mask of whole bytes), and their values (other bits 0).
pub(crate) type PatchWord = [u32; 3];

/// Parses `VICTORY_MASKED_PATCH`: 0 off (the default), 1 on, 2 in turn (`alt`).
pub(crate) fn parse_mode(raw: Option<&str>) -> u8 {
    match raw.map(str::trim) {
        Some("1") => 1,
        Some("alt") => 2,
        _ => 0,
    }
}

/// The words of a masked patch for the changed bytes `runs` (offset, bytes;
/// in order, offsets in `title`) of a page at offset `at` of the copy,
/// `title` holding the page's new bytes: appended to `out`, one word per
/// dword touched.
pub(crate) fn patch_words(at: usize, title: &[u8], runs: &[(usize, usize)], out: &mut Vec<PatchWord>) {
    for &(r, m) in runs {
        for k in r..r + m {
            let offset = at + k;
            let word = (offset & !3) as u32;
            let lane = ((offset & 3) * 8) as u32;
            let (mask, value) = (0xffu32 << lane, u32::from(title[k]) << lane);
            match out.last_mut() {
                Some(w) if w[0] == word => {
                    w[1] |= mask;
                    w[2] = (w[2] & !mask) | value;
                }
                _ => out.push([word, mask, value]),
            }
        }
    }
}

/// `words` in the order of their offsets, those of one dword folded into
/// one in the order they were made (a later word's bytes win): the patch's
/// threads then never store the same dword.
pub(crate) fn folded(mut words: Vec<PatchWord>) -> Vec<PatchWord> {
    // Stable: words of one offset keep their order.
    words.sort_by_key(|w| w[0]);
    let mut out: Vec<PatchWord> = Vec::with_capacity(words.len());
    for w in words {
        match out.last_mut() {
            Some(last) if last[0] == w[0] => {
                last[2] = (last[2] & !w[1]) | (w[2] & w[1]);
                last[1] |= w[1];
            }
            _ => out.push(w),
        }
    }
    out
}

/// What the patch does to a dword (the shader's store, for the tests).
#[cfg(test)]
pub(crate) fn patched_word(old: u32, w: PatchWord) -> u32 {
    (old & !w[1]) | (w[2] & w[1])
}

#[cfg(test)]
mod tests {
    use super::{PatchWord, folded, parse_mode, patch_words, patched_word};

    fn changed_runs_ref(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        let n = now.len().min(was.len());
        let mut runs = Vec::new();
        let mut i = 0;
        while i < n {
            while i < n && now[i] == was[i] {
                i += 1;
            }
            if i >= n {
                break;
            }
            let first = i;
            while i < n && now[i] != was[i] {
                i += 1;
            }
            runs.push((first, i - first));
        }
        runs
    }

    #[test]
    fn mode_switch_is_opt_in() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("")), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("2")), 0);
        assert_eq!(parse_mode(Some("true")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some(" 1 ")), 1);
        assert_eq!(parse_mode(Some("alt")), 2);
        assert_eq!(parse_mode(Some(" alt ")), 2);
    }

    /// The patch stores the title's changed bytes and nothing else: every
    /// byte a "flight" wrote on the card between them stays, however many
    /// runs there are and wherever they fall in their dwords.
    #[test]
    fn the_patch_stores_only_the_changed_bytes() {
        let n = 4096usize;
        let at = 3 * 65536 + 4; // the page's offset in the copy (a multiple of 4)
        let old: Vec<u8> = (0..n).map(|i| (i * 7 + 1) as u8).collect();
        // The title changes every third byte and a long run.
        let mut title = old.clone();
        for i in (0..n).step_by(3) {
            title[i] ^= 0x5a;
        }
        for b in &mut title[1000..1100] {
            *b = !*b;
        }
        let runs = changed_runs_ref(&title, &old);
        assert!(runs.len() > 1000);
        // The card's side after the flights: the old bytes, but a flight
        // stored into bytes the title did not change.
        let mut card = old.clone();
        let mut flight = vec![false; n];
        for i in (1..n).step_by(5) {
            if title[i] == old[i] {
                card[i] = 0xee;
                flight[i] = true;
            }
        }
        let mut words: Vec<PatchWord> = Vec::new();
        patch_words(at, &title, &runs, &mut words);
        let words = folded(words);
        for pair in words.windows(2) {
            assert!(pair[0][0] < pair[1][0], "folded offsets must be strictly increasing");
        }
        for w in &words {
            assert_eq!(w[0] % 4, 0);
            let k = w[0] as usize - at;
            let mut dword = [0u8; 4];
            dword.copy_from_slice(&card[k..k + 4]);
            let new = patched_word(u32::from_le_bytes(dword), *w).to_le_bytes();
            card[k..k + 4].copy_from_slice(&new);
        }
        for i in 0..n {
            let want = if flight[i] { 0xee } else { title[i] };
            assert_eq!(card[i], want, "byte {i}");
        }
    }

    /// Words of one dword made at different times fold into one, the later
    /// bytes winning, in offset order.
    #[test]
    fn words_of_one_dword_fold_in_order() {
        let words = vec![
            [8, 0x0000_00ff, 0x11],
            [0, 0xff00_0000, 0x2200_0000],
            [8, 0x0000_ffff, 0x3344],
        ];
        assert_eq!(
            folded(words),
            vec![[0, 0xff00_0000, 0x2200_0000], [8, 0x0000_ffff, 0x3344]]
        );
        // Non-overlapping and partially overlapping updates to the same dword:
        // earlier untouched lanes stay set and later overlapping lanes win.
        let mixed = vec![
            [12, 0x0000_ffff, 0x0000_bbaa],
            [12, 0x00ff_ff00, 0x00dd_cc00],
        ];
        assert_eq!(folded(mixed), vec![[12, 0x00ff_ffff, 0x00dd_ccaa]]);
        let mut out = Vec::new();
        patch_words(0, &[1, 2, 3, 4, 5, 6], &[(1, 2), (5, 1)], &mut out);
        assert_eq!(out, vec![[0, 0x00ff_ff00, 0x0003_0200], [4, 0x0000_ff00, 0x0000_0600]]);
    }

    /// Unaligned page offsets (`at % 4 != 0`) and cross-dword runs never touch
    /// neighbouring bytes in the leading or trailing partial dwords.
    #[test]
    fn unaligned_start_preserves_neighbouring_dword_bytes() {
        for align in 0..4usize {
            let at = 16 + align;
            let title = [0x10u8, 0x21, 0x32, 0x43, 0x54, 0x65];
            let runs = [(0usize, 1usize), (2, 3), (5, 1)];
            let mut card = [0xaau8; 32];
            let mut words = Vec::new();
            patch_words(at, &title, &runs, &mut words);
            let words = folded(words);
            for w in &words {
                assert_eq!(w[0] % 4, 0);
                let off = w[0] as usize;
                let mut dword = [0u8; 4];
                dword.copy_from_slice(&card[off..off + 4]);
                let new = patched_word(u32::from_le_bytes(dword), *w).to_le_bytes();
                card[off..off + 4].copy_from_slice(&new);
            }
            for (idx, &byte) in card.iter().enumerate() {
                let want = if idx == at {
                    0x10
                } else if idx == at + 2 {
                    0x32
                } else if idx == at + 3 {
                    0x43
                } else if idx == at + 4 {
                    0x54
                } else if idx == at + 5 {
                    0x65
                } else {
                    0xaa
                };
                assert_eq!(byte, want, "align={align} byte={idx}");
            }
        }
    }

    #[test]
    fn empty_runs_emit_no_words() {
        let mut out = Vec::new();
        patch_words(64, &[1, 2, 3, 4], &[], &mut out);
        patch_words(64, &[1, 2, 3, 4], &[(1, 0)], &mut out);
        assert!(out.is_empty());
        assert!(folded(out).is_empty());
    }
}
