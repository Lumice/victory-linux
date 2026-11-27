//! Pure byte-mask word packing, folding, per-4 KiB-block exact skip bitmaps,
//! and piece-run coalescing for `VICTORY_MASKED_PATCH`
//! (`shadow::Shadow::merge_under_writes`, `shadow::Shadow::card_merge_relay`,
//! `host::MASKED_PATCH`). Kept apart from D3D12 so all byte/mask/coalescing
//! logic can be unit-tested on the host without a GPU.

/// One dword of a masked patch: its byte offset in the copy (a multiple of 4),
/// the bytes it sets (a mask of whole bytes), and their values (other bits 0).
pub(crate) type PatchWord = [u32; 3];

/// Size of one exact byte-mask skip block: 4 KiB (512-byte bitmap = 64 x u64).
pub(crate) const PATCH_BLOCK_BYTES: usize = 4096;
/// Number of 64-bit bitmap words per [`PatchBlock`].
pub(crate) const PATCH_BLOCK_WORDS: usize = PATCH_BLOCK_BYTES / 64;

/// Exact byte-level skip bitmap for one 4 KiB-aligned block `[base, base + 4096)`
/// of a copy: bit `i % 64` of `bits[i / 64]` is set iff copy byte offset
/// `base + i` was written by a masked patch.
///
/// Used in place of storing raw byte-run tuples in `Card::patch` and `Card::sent`:
/// 40 patched pages cost ~20 KiB instead of 142k+ tuples, while preserving exact
/// per-byte relay filtering so real shader writes on the same page are never dropped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PatchBlock {
    pub(crate) base: usize,
    pub(crate) bits: [u64; PATCH_BLOCK_WORDS],
}

impl PatchBlock {
    pub(crate) const fn empty(base: usize) -> Self {
        Self {
            base,
            bits: [0u64; PATCH_BLOCK_WORDS],
        }
    }

    /// Sets bits `[from, to)` relative to `self.base` (`0 <= from <= to <= PATCH_BLOCK_BYTES`).
    pub(crate) fn set_range(&mut self, from: usize, to: usize) {
        debug_assert!(to <= PATCH_BLOCK_BYTES);
        if from >= to {
            return;
        }
        let w0 = from >> 6;
        let b0 = from & 63;
        let w1 = (to - 1) >> 6;
        let b1 = (to - 1) & 63;
        let lo_mask = u64::MAX << b0;
        let hi_mask = u64::MAX >> (63 - b1);
        if w0 == w1 {
            self.bits[w0] |= lo_mask & hi_mask;
        } else {
            self.bits[w0] |= lo_mask;
            for word in &mut self.bits[(w0 + 1)..w1] {
                *word = u64::MAX;
            }
            self.bits[w1] |= hi_mask;
        }
    }

    /// ORs `other`'s bits into `self` (both must share `base`).
    pub(crate) fn union_with(&mut self, other: &Self) {
        debug_assert_eq!(self.base, other.base);
        for (dst, &src) in self.bits.iter_mut().zip(&other.bits) {
            *dst |= src;
        }
    }

    /// Tight `[lo, hi)` byte offset span covering all set bits in this block,
    /// or `None` if no bits are set.
    pub(crate) fn byte_span(&self) -> Option<(usize, usize)> {
        let w0 = self.bits.iter().position(|&w| w != 0)?;
        let w1 = self.bits.iter().rposition(|&w| w != 0)?;
        let first = w0 * 64 + self.bits[w0].trailing_zeros() as usize;
        let last = w1 * 64 + (63 - self.bits[w1].leading_zeros() as usize);
        Some((self.base + first, self.base + last + 1))
    }

    /// Whether copy offset `offset` is set in this block.
    #[cfg(test)]
    pub(crate) fn contains(&self, offset: usize) -> bool {
        if offset < self.base || offset >= self.base + PATCH_BLOCK_BYTES {
            return false;
        }
        let rel = offset - self.base;
        (self.bits[rel >> 6] >> (rel & 63)) & 1 != 0
    }
}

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
    if words.windows(2).all(|p| p[0][0] < p[1][0]) {
        return words;
    }
    // Stable: words of one offset keep their order.
    words.sort_by_key(|w| w[0]);
    let mut write = 0usize;
    for read in 0..words.len() {
        let w = words[read];
        if write > 0 && words[write - 1][0] == w[0] {
            let last = &mut words[write - 1];
            last[2] = (last[2] & !w[1]) | (w[2] & w[1]);
            last[1] |= w[1];
        } else {
            words[write] = w;
            write += 1;
        }
    }
    words.truncate(write);
    words
}

/// Records the exact changed bytes `runs` (offset, bytes; offsets relative to
/// `at`) into the sorted, unique-`base` list of 4 KiB [`PatchBlock`] bitmaps.
pub(crate) fn record_patch_blocks(blocks: &mut Vec<PatchBlock>, at: usize, runs: &[(usize, usize)]) {
    let mut cur_idx: Option<usize> = None;
    for &(r, m) in runs {
        if m == 0 {
            continue;
        }
        let mut pos = at + r;
        let end = pos + m;
        while pos < end {
            let base = pos & !(PATCH_BLOCK_BYTES - 1);
            let block_end = (base + PATCH_BLOCK_BYTES).min(end);
            let idx = if let Some(i) = cur_idx
                && blocks.get(i).is_some_and(|b| b.base == base)
            {
                i
            } else if blocks.last().is_some_and(|b| b.base == base) {
                blocks.len() - 1
            } else if blocks.last().is_none_or(|b| b.base < base) {
                blocks.push(PatchBlock::empty(base));
                blocks.len() - 1
            } else {
                match blocks.binary_search_by_key(&base, |b| b.base) {
                    Ok(i) => i,
                    Err(i) => {
                        blocks.insert(i, PatchBlock::empty(base));
                        i
                    }
                }
            };
            cur_idx = Some(idx);
            blocks[idx].set_range(pos - base, block_end - base);
            pos = block_end;
        }
    }
}

/// Merges every [`PatchBlock`] from sorted `src` that overlaps `[from, to)` into
/// sorted `dst` (unioning bitmaps where `base` matches).
pub(crate) fn merge_patch_blocks(dst: &mut Vec<PatchBlock>, src: &[PatchBlock], from: usize, to: usize) {
    if from >= to || src.is_empty() {
        return;
    }
    let start = src.partition_point(|b| b.base + PATCH_BLOCK_BYTES <= from);
    for b in &src[start..] {
        if b.base >= to {
            break;
        }
        if let Some(last) = dst.last_mut()
            && last.base == b.base
        {
            last.union_with(b);
        } else if dst.last().is_none_or(|d| d.base < b.base) {
            dst.push(b.clone());
        } else {
            match dst.binary_search_by_key(&b.base, |d| d.base) {
                Ok(i) => dst[i].union_with(b),
                Err(i) => dst.insert(i, b.clone()),
            }
        }
    }
}

/// Finds the tightest `(first, last)` byte indices relative to `base_at` within
/// `spans` (sorted, non-overlapping copy-offset intervals inside
/// `[base_at, base_at + gpu.len()]`) where `gpu[k] != held[k]` and byte
/// `base_at + k` is NOT marked in sorted `patch_blocks`.
///
/// Returns `None` if every differing byte is skipped by `spans` or `patch_blocks`.
pub(crate) fn unskipped_diff_bounds(
    base_at: usize,
    spans: &[(usize, usize)],
    gpu: &[u8],
    held: &[u8],
    patch_blocks: &[PatchBlock],
) -> Option<(usize, usize)> {
    debug_assert_eq!(gpu.len(), held.len());
    let limit = base_at + gpu.len();
    let mut first: Option<usize> = None;
    let mut last: usize = 0;

    let scan_slice = |first: &mut Option<usize>, last: &mut usize, ra: usize, rb: usize| {
        if let Some(d) = gpu[ra..rb].iter().zip(&held[ra..rb]).position(|(g, h)| g != h) {
            let f = ra + d;
            let l = ra + gpu[ra..rb].iter().zip(&held[ra..rb]).rposition(|(g, h)| g != h).unwrap_or(d);
            if first.is_none() {
                *first = Some(f);
            }
            *last = l;
        }
    };

    let mut blk_idx = 0usize;
    for &(raw_a, raw_b) in spans {
        let a = raw_a.max(base_at);
        let b = raw_b.min(limit);
        if a >= b {
            continue;
        }
        if patch_blocks.is_empty() {
            scan_slice(&mut first, &mut last, a - base_at, b - base_at);
            continue;
        }
        let mut pos = a;
        while pos < b {
            while blk_idx < patch_blocks.len() && patch_blocks[blk_idx].base + PATCH_BLOCK_BYTES <= pos {
                blk_idx += 1;
            }
            let Some(blk) = patch_blocks.get(blk_idx) else {
                // No more patch blocks at or above `pos`.
                scan_slice(&mut first, &mut last, pos - base_at, b - base_at);
                break;
            };
            if pos < blk.base {
                let seg_end = b.min(blk.base);
                scan_slice(&mut first, &mut last, pos - base_at, seg_end - base_at);
                pos = seg_end;
                continue;
            }
            // `pos` lies inside `blk`: step 64-byte bitmap word by word.
            let seg_end = b.min(blk.base + PATCH_BLOCK_BYTES);
            while pos < seg_end {
                let in_blk = pos - blk.base;
                let word_idx = in_blk >> 6;
                let word_end = seg_end.min(blk.base + (word_idx + 1) * 64);
                let mask = blk.bits[word_idx];
                if mask == u64::MAX {
                    pos = word_end;
                    continue;
                }
                if mask == 0 {
                    scan_slice(&mut first, &mut last, pos - base_at, word_end - base_at);
                    pos = word_end;
                    continue;
                }
                let mut cur = pos;
                let mut bit = in_blk & 63;
                while cur < word_end {
                    if (mask >> bit) & 1 == 0 {
                        let rel = cur - base_at;
                        if gpu[rel] != held[rel] {
                            if first.is_none() {
                                first = Some(rel);
                            }
                            last = rel;
                        }
                    }
                    cur += 1;
                    bit += 1;
                }
                pos = word_end;
            }
        }
    }

    first.map(|f| (f, last))
}

/// Merges `gpu` into `held` and `title` over copy-offset interval
/// `[span_from, span_to)` (where `gpu`, `held`, and `title` all start at copy
/// offset `base_at`), skipping every byte whose bit is set in sorted
/// `patch_blocks`. Matches `shadow::merge_piece` bit-for-bit on all unskipped
/// bytes and returns `true` iff any byte of `title` changed.
pub(crate) fn merge_span_skipping_blocks(
    base_at: usize,
    span_from: usize,
    span_to: usize,
    gpu: &[u8],
    held: &mut [u8],
    title: &mut [u8],
    patch_blocks: &[PatchBlock],
) -> bool {
    debug_assert_eq!(gpu.len(), held.len());
    debug_assert_eq!(gpu.len(), title.len());
    let limit = base_at + gpu.len();
    let a = span_from.max(base_at);
    let b = span_to.min(limit);
    if a >= b {
        return false;
    }

    let merge_slice = |ra: usize, rb: usize, gpu: &[u8], held: &mut [u8], title: &mut [u8]| -> u8 {
        let mut differs = 0u8;
        for ((&g, h), t) in gpu[ra..rb].iter().zip(&mut held[ra..rb]).zip(&mut title[ra..rb]) {
            let wrote = if g != *h { 0xffu8 } else { 0 };
            let merged = (*t & !wrote) | (g & wrote);
            differs |= merged ^ *t;
            *t = merged;
            *h = (*h & !wrote) | (g & wrote);
        }
        differs
    };

    let mut differs = 0u8;
    let mut pos = a;
    let mut blk_idx = patch_blocks.partition_point(|blk| blk.base + PATCH_BLOCK_BYTES <= pos);
    while pos < b {
        while blk_idx < patch_blocks.len() && patch_blocks[blk_idx].base + PATCH_BLOCK_BYTES <= pos {
            blk_idx += 1;
        }
        let Some(blk) = patch_blocks.get(blk_idx) else {
            differs |= merge_slice(pos - base_at, b - base_at, gpu, held, title);
            break;
        };
        if pos < blk.base {
            let seg_end = b.min(blk.base);
            differs |= merge_slice(pos - base_at, seg_end - base_at, gpu, held, title);
            pos = seg_end;
            continue;
        }
        let seg_end = b.min(blk.base + PATCH_BLOCK_BYTES);
        while pos < seg_end {
            let in_blk = pos - blk.base;
            let word_idx = in_blk >> 6;
            let word_end = seg_end.min(blk.base + (word_idx + 1) * 64);
            let mask = blk.bits[word_idx];
            if mask == u64::MAX {
                pos = word_end;
                continue;
            }
            if mask == 0 {
                differs |= merge_slice(pos - base_at, word_end - base_at, gpu, held, title);
                pos = word_end;
                continue;
            }
            let mut cur = pos;
            let mut bit = in_blk & 63;
            while cur < word_end {
                if (mask >> bit) & 1 == 0 {
                    let rel = cur - base_at;
                    let g = gpu[rel];
                    let h = &mut held[rel];
                    let t = &mut title[rel];
                    let wrote = if g != *h { 0xffu8 } else { 0 };
                    let merged = (*t & !wrote) | (g & wrote);
                    differs |= merged ^ *t;
                    *t = merged;
                    *h = (*h & !wrote) | (g & wrote);
                }
                cur += 1;
                bit += 1;
            }
            pos = word_end;
        }
    }
    differs != 0
}

/// Coalesces a sorted list of [`PatchBlock`]s into contiguous `piece`-byte
/// title-memory piece runs `(first_piece, piece_count)` for a copy starting at
/// title address `start` of length `len`.
///
/// Mirrors `shadow::card_run` + `shadow::joined_piece_runs` so the piece-run
/// coalescing math can be tested directly on the host.
#[cfg(test)]
pub(crate) fn coalesce_block_pieces(blocks: &[PatchBlock], start: usize, len: usize, piece: usize) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    let base_piece = start / piece;
    for b in blocks {
        let Some((lo, hi)) = b.byte_span() else {
            continue;
        };
        let hi = hi.min(len);
        if lo >= hi {
            continue;
        }
        let first = ((start + lo) / piece - base_piece) as u32;
        let last = ((start + hi - 1) / piece - base_piece) as u32;
        let count = last - first + 1;
        match runs.last_mut() {
            Some(prev) if first <= prev.0 + prev.1 => {
                prev.1 = prev.1.max(first + count - prev.0);
            }
            _ => runs.push((first, count)),
        }
    }
    runs
}

/// What the patch does to a dword (the shader's store, for the tests).
#[cfg(test)]
pub(crate) fn patched_word(old: u32, w: PatchWord) -> u32 {
    (old & !w[1]) | (w[2] & w[1])
}

#[cfg(test)]
mod tests {
    use super::{
        PATCH_BLOCK_BYTES, PatchWord, coalesce_block_pieces, folded, merge_patch_blocks,
        merge_span_skipping_blocks, parse_mode, patch_words, patched_word, record_patch_blocks, unskipped_diff_bounds,
    };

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

    fn outside_ref(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        skip.sort_unstable();
        let mut out = Vec::new();
        let mut at = from;
        for (a, b) in skip {
            if b <= at {
                continue;
            }
            if a >= to {
                break;
            }
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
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
        // Fast-path: strictly increasing offsets return identically.
        let sorted = vec![[0, 0xff, 0x11], [4, 0xff00, 0x2200], [16, 0xffff_ffff, 0xdead_beef]];
        assert_eq!(folded(sorted.clone()), sorted);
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

    /// Tens of thousands of scattered byte runs across ~40 patched pages collapse
    /// into at most one 4 KiB PatchBlock per page and a handful of contiguous
    /// 64 KiB piece runs, while keeping every exact byte bit intact.
    #[test]
    fn scattered_runs_coalesce_into_blocks_and_piece_runs() {
        const PIECE: usize = 65536;
        // 40 patched pages in 3 clusters across a 16 MiB copy:
        // - pages 0..16 (piece 0)
        // - pages 16..20 (piece 1, adjacent to piece 0 -> merges into one run 0..2)
        // - pages 64..76 (piece 4)
        // - pages 128..136 (piece 8)
        let mut page_indices = Vec::new();
        page_indices.extend(0..20usize);
        page_indices.extend(64..76usize);
        page_indices.extend(128..136usize);
        assert_eq!(page_indices.len(), 40);

        let mut blocks = Vec::new();
        let mut total_runs = 0usize;
        // Build ~2,048 tiny 1-byte runs per page (~81,920 runs total).
        let page_runs: Vec<(usize, usize)> = (0..4096).step_by(2).map(|i| (i, 1)).collect();
        for &p in &page_indices {
            record_patch_blocks(&mut blocks, p * 4096, &page_runs);
            total_runs += page_runs.len();
        }
        assert_eq!(total_runs, 81_920);
        assert_eq!(blocks.len(), 40, "one 4 KiB block per patched page");
        for pair in blocks.windows(2) {
            assert!(pair[0].base < pair[1].base, "blocks strictly sorted by base");
        }
        // Coalesced piece runs: 3 runs (pieces 0..2, piece 4, piece 8), not 81,920!
        let pieces = coalesce_block_pieces(&blocks, 0x1_0000_0000, 16 << 20, PIECE);
        assert_eq!(pieces, vec![(0, 2), (4, 1), (8, 1)]);

        // Exact byte membership matches every single even byte on patched pages and no odd byte.
        for &p in &page_indices {
            let blk = blocks.iter().find(|b| b.base == p * 4096).unwrap();
            assert_eq!(blk.byte_span(), Some((p * 4096, p * 4096 + 4095)));
            for off in [0usize, 1, 63, 64, 65, 4094, 4095] {
                assert_eq!(blk.contains(p * 4096 + off), off % 2 == 0);
            }
        }
    }

    /// Out-of-order page updates, cross-4 KiB-block runs, and unaligned copy
    /// starts coalesce cleanly and never drop or invent a piece.
    #[test]
    fn unaligned_and_out_of_order_blocks_coalesce_exact_pieces() {
        const PIECE: usize = 65536;
        let mut blocks = Vec::new();
        // Record out of order, including a run straddling the 4096 boundary and
        // a duplicate update to an existing block.
        record_patch_blocks(&mut blocks, 8190, &[(0, 6)]); // 8190..8196 (blocks 4096 and 8192)
        record_patch_blocks(&mut blocks, 0, &[(5, 10), (4090, 12)]); // 5..15, 4090..4102 (blocks 0 and 4096)
        record_patch_blocks(&mut blocks, 4096, &[(100, 3)]); // into existing block 4096
        assert_eq!(blocks.iter().map(|b| b.base).collect::<Vec<_>>(), vec![0, 4096, 8192]);
        assert_eq!(blocks[0].byte_span(), Some((5, 4096)));
        assert_eq!(blocks[1].byte_span(), Some((4096, 8192)));
        assert_eq!(blocks[2].byte_span(), Some((8192, 8196)));

        // Unaligned copy start (`start = 65536 - 100`):
        // offset 5..15 is in piece 0 (title addr 65441..65451);
        // offset 100+ is in piece 1 (title addr 65536+);
        // block 0 alone spans pieces 0 and 1!
        let mut single = Vec::new();
        record_patch_blocks(&mut single, 0, &[(50, 10)]); // title addr 65486..65496 -> only piece 0
        assert_eq!(coalesce_block_pieces(&single, PIECE - 100, 16384, PIECE), vec![(0, 1)]);
        record_patch_blocks(&mut single, 0, &[(95, 10)]); // crosses 65536 -> pieces 0 and 1
        assert_eq!(coalesce_block_pieces(&single, PIECE - 100, 16384, PIECE), vec![(0, 2)]);
    }

    /// Merging multiple sent-patch batches into a relay slice unions overlapping
    /// blocks and ignores blocks outside `[from, to)`.
    #[test]
    fn merge_patch_blocks_filters_and_unions_batches() {
        let mut b1 = Vec::new();
        record_patch_blocks(&mut b1, 0, &[(0, 4)]);
        record_patch_blocks(&mut b1, 4096, &[(10, 2)]);
        record_patch_blocks(&mut b1, 16384, &[(1, 1)]);

        let mut b2 = Vec::new();
        record_patch_blocks(&mut b2, 4096, &[(11, 4)]); // overlaps block 4096
        record_patch_blocks(&mut b2, 8192, &[(0, 4096)]); // full block

        let mut merged = Vec::new();
        merge_patch_blocks(&mut merged, &b1, 4096, 12288);
        merge_patch_blocks(&mut merged, &b2, 4096, 12288);
        assert_eq!(merged.iter().map(|b| b.base).collect::<Vec<_>>(), vec![4096, 8192]);
        // Block 4096 has 10..15 set (union of 10..12 and 11..15).
        for i in 8..17 {
            assert_eq!(merged[0].contains(4096 + i), (10..15).contains(&i));
        }
        // Block 8192 is completely set.
        assert!(merged[1].bits.iter().all(|&w| w == u64::MAX));
    }

    /// Exact byte-bitmap relay merge preserves real shader writes on the VERY
    /// SAME 4 KiB page (and even in the SAME 4-byte dword!) as masked-patched
    /// CPU bytes, while protecting every masked-patched CPU byte from stale GPU
    /// fetches — and matches the naive per-byte `outside` reference bit-for-bit.
    #[test]
    fn relay_merge_with_patch_blocks_matches_exact_byte_skip() {
        const LEN: usize = 3 * PATCH_BLOCK_BYTES; // 12 KiB
        let old: Vec<u8> = (0..LEN).map(|i| ((i * 13 + 5) & 0xff) as u8).collect();
        let mut title = old.clone();
        let mut held = old.clone();
        let mut gpu = old.clone();

        // CPU masked-patches scattered bytes across blocks 0 and 1 (including
        // partial 64-byte words, a full 64-byte word, and bytes sharing dwords
        // with shader writes).
        let mut patch_blocks = Vec::new();
        let mut block0_runs = Vec::new();
        for i in (0..PATCH_BLOCK_BYTES).step_by(3) {
            title[i] ^= 0x5a;
            held[i] = title[i];
            block0_runs.push((i, 1));
        }
        // Full 64-byte word in block 1 (offsets 4096+128..4096+192) plus partial word.
        let block1_runs = vec![(128usize, 64usize), (200, 7), (4090, 6)];
        for &(r, m) in &block1_runs {
            for k in r..r + m {
                let off = PATCH_BLOCK_BYTES + k;
                title[off] ^= 0xa5;
                held[off] = title[off];
            }
        }
        record_patch_blocks(&mut patch_blocks, 0, &block0_runs);
        record_patch_blocks(&mut patch_blocks, PATCH_BLOCK_BYTES, &block1_runs);

        // Normal dirty skip interval in block 2 (offsets 8192+500..8192+600).
        let dirty_skip = vec![(2 * PATCH_BLOCK_BYTES + 500, 2 * PATCH_BLOCK_BYTES + 600)];
        for off in dirty_skip[0].0..dirty_skip[0].1 {
            title[off] ^= 0x33;
            held[off] = title[off];
        }

        // Meanwhile, an earlier flight's shaders wrote bytes across ALL 3 blocks,
        // including bytes right next to patched bytes in the same 4-byte dwords!
        let shader_offsets = [
            1usize, // shares dword 0 with patched byte 0!
            2,      // shares dword 0 with patched byte 0 and 3!
            64,     // unpatched byte right at a 64-byte boundary (64 % 3 != 0)
            4095,   // end of block 0 (4095 % 3 == 0 -> patched, so must be skipped!)
            4096 + 10,
            4096 + 150, // inside full-patched 64-byte word -> must be skipped!
            4096 + 199, // 1 byte before patched run 200..207 -> MUST LAND!
            4096 + 207, // 1 byte after patched run 200..207 -> MUST LAND!
            2 * PATCH_BLOCK_BYTES + 550, // inside dirty_skip -> must be skipped!
            2 * PATCH_BLOCK_BYTES + 700, // in block 2 outside dirty_skip -> MUST LAND!
        ];
        for &off in &shader_offsets {
            gpu[off] ^= 0xc3;
        }

        // Reference implementation using naive exact per-byte `outside` skip list.
        let mut ref_skip_intervals: Vec<(usize, usize)> = dirty_skip.clone();
        for &(r, m) in &block0_runs {
            ref_skip_intervals.push((r, r + m));
        }
        for &(r, m) in &block1_runs {
            ref_skip_intervals.push((PATCH_BLOCK_BYTES + r, PATCH_BLOCK_BYTES + r + m));
        }
        let mut ref_held = held.clone();
        let mut ref_title = title.clone();
        let mut ref_changed = false;
        for (a, b) in outside_ref(0, LEN, ref_skip_intervals) {
            for k in a..b {
                if gpu[k] != ref_held[k] {
                    if gpu[k] != ref_title[k] {
                        ref_changed = true;
                    }
                    ref_title[k] = gpu[k];
                    ref_held[k] = gpu[k];
                }
            }
        }

        // Our fast bitmap implementation (with `unskipped_diff_bounds` narrowing).
        let unskipped = outside_ref(0, LEN, dirty_skip);
        let bounds = unskipped_diff_bounds(0, &unskipped, &gpu, &held, &patch_blocks);
        assert_eq!(bounds, Some((1, 2 * PATCH_BLOCK_BYTES + 700)));
        let (lo, hi) = bounds.unwrap();
        let mut got_held = held.clone();
        let mut got_title = title.clone();
        let mut got_changed = false;
        for &(a, b) in &unskipped {
            let ca = a.max(lo);
            let cb = b.min(hi + 1);
            if ca < cb {
                got_changed |= merge_span_skipping_blocks(
                    lo,
                    ca,
                    cb,
                    &gpu[lo..=hi],
                    &mut got_held[lo..=hi],
                    &mut got_title[lo..=hi],
                    &patch_blocks,
                );
            }
        }

        assert_eq!(got_changed, ref_changed);
        assert_eq!(got_held, ref_held, "held must match naive exact skip bit-for-bit");
        assert_eq!(got_title, ref_title, "title must match naive exact skip bit-for-bit");
        // Verify specific critical bytes directly:
        assert_eq!(got_title[0], old[0] ^ 0x5a, "patched CPU byte 0 survived stale fetch");
        assert_eq!(got_title[1], old[1] ^ 0xc3, "shader byte 1 in same dword landed");
        assert_eq!(got_title[4096 + 199], old[4096 + 199] ^ 0xc3, "shader byte adjacent to patch landed");
        assert_eq!(got_title[4096 + 150], old[4096 + 150] ^ 0xa5, "patched byte in full 64B word survived");
        assert_eq!(got_title[4096 + 207], old[4096 + 207] ^ 0xc3, "shader byte after patch landed");
    }

    /// When every differing byte between `gpu` and `held` is covered by
    /// `patch_blocks`, `unskipped_diff_bounds` returns `None` so the relay skips
    /// `read_into` / `write_mapped` completely.
    #[test]
    fn all_diffs_covered_by_patch_blocks_returns_none() {
        let old = vec![0x11u8; 4096];
        let mut held = old.clone();
        let mut blocks = Vec::new();
        let runs = vec![(10usize, 5usize), (500, 128), (4090, 6)];
        for &(r, m) in &runs {
            for k in r..r + m {
                held[k] = 0x22;
            }
        }
        record_patch_blocks(&mut blocks, 0, &runs);
        assert_eq!(unskipped_diff_bounds(0, &[(0, 4096)], &old, &held, &blocks), None);
    }
}
