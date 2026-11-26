//! Bookkeeping of the pass over the view heap's buffer views for shaders
//! that pick them by a computed index (`draw::State::heap_buffers`): which
//! slots it looks at again, and the span of each host copy their views
//! read. Kept apart from D3D12 so that it can be tested alone.
//!
//! The pass used to look again at every buffer view of the heap (81,000 in
//! the world) every 16 passes, and to rebuild the spans of all host copies
//! from all views every pass. Now a slot is looked at again only when
//! - its buffer view was written or went (the heap's own set of changes);
//! - the view table entry its record names was freed (the title released
//!   the resource: `descriptor::forget`), which leaves the record as it was;
//! - its record in title memory is not the one seen at the last look (a
//!   record copied by the title itself, past the API); a compare of 12
//!   bytes per slot in slot order, no lock and no lookup;
//! - it found no host copy at its last look: every 16 passes, as before;
//! - every [`FULL_EVERY`] passes, all of them, as a safety net.
//!
//! The span of a copy is worked out again only when one of its slots went.
//!
//! From fork pull request #523, as darkworldhm's snapshot carries it. Here
//! the pass is taken only with `VICTORY_HEAP_PASS_MARKED` ([`marked`]);
//! unset, `draw::State::heap_buffers` runs as it always did.

use std::collections::{BTreeMap, HashMap, HashSet};

/// Passes between two looks at every slot, besides those marked.
pub(crate) const FULL_EVERY: u64 = 256;
/// Passes between two looks at slots that found no host copy (and between
/// two looks at every slot with the old pass).
pub(crate) const ORPHANS_EVERY: u64 = 16;

fn parse_mode(raw: Option<&str>) -> u8 {
    match raw {
        Some("1") => 1,
        Some("alt") => 2,
        _ => 0,
    }
}

/// Test override for [`marked`] (`0` env/default, `1` force off, `2` force on).
#[cfg(test)]
pub(crate) static TEST_FORCE_MARKED: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0);

/// What `VICTORY_HEAP_PASS_MARKED` says: 0 unset (off), 1 on, 2 in turn.
fn mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var("VICTORY_HEAP_PASS_MARKED").ok().as_deref()))
}

/// Whether the switch is set at all (`1` or `alt`): the table entries freed
/// are then noted for the pass (`descriptor::forget`), in both phases of
/// `alt`.
pub(crate) fn marked_set() -> bool {
    #[cfg(test)]
    if TEST_FORCE_MARKED.load(std::sync::atomic::Ordering::Relaxed) != 0 {
        return true;
    }
    mode() != 0
}

/// Set when `alt` turns the marked pass on again: what it kept is from
/// before the other pass's turn, and the other pass took the heap's changes
/// meanwhile. The marked pass then starts anew (every slot), and has the
/// other pass start anew at its next turn.
pub(crate) static RESUMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set when `alt` turns the marked pass off: see [`marked_paused`].
static PAUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// With `alt` only: whether the marked pass's turn has just ended (true
/// once for each end), so that what it kept can be let go for the other
/// pass's turn. False, with nothing but the switch read, when the switch
/// is unset or `1`.
pub(crate) fn marked_paused() -> bool {
    mode() == 2 && PAUSED.swap(false, std::sync::atomic::Ordering::Relaxed)
}

/// Whether the pass over the heap's buffer views looks only at marked
/// slots now (`VICTORY_HEAP_PASS_MARKED=1`; off by default: every slot
/// every 16 passes, as before). `alt`: twenty seconds with, twenty without,
/// in turn, each change said in the log; the first pass of each turn looks
/// at every slot.
pub(crate) fn marked() -> bool {
    #[cfg(test)]
    match TEST_FORCE_MARKED.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    match mode() {
        0 => false,
        1 => true,
        _ => {
            use std::sync::atomic::Ordering::Relaxed;
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), Relaxed) != u8::from(on) {
                if on {
                    RESUMED.store(true, Relaxed);
                } else {
                    PAUSED.store(true, Relaxed);
                }
                tracing::info!(
                    "the pass over the heap's buffer views looks only at marked slots from now (VICTORY_HEAP_PASS_MARKED=alt): {}",
                    if on { "ON" } else { "off, every slot every 16 passes as usual" }
                );
            }
            on
        }
    }
}

/// A slot's record in title memory: the tag and two words
/// (`descriptor::record_at`).
pub(crate) type Record = [u32; 3];

struct Slot {
    copy: usize,
    from: u64,
    to: u64,
    record: Record,
}

struct Copy<C> {
    copy: C,
    slots: HashSet<u32>,
    from: u64,
    to: u64,
    /// A slot went: the span is worked out again from those left.
    stale: bool,
}

/// What a pass looks at (see the module).
pub(crate) struct Picked<C> {
    passes: u64,
    /// In slot order: every pass reads the record of each of them from
    /// title memory ([`Picked::plan`]), and in the order of a hash table
    /// those reads fall all over the heap. With 163,000 views kept the
    /// plan took 1,195 ms of the 10 s profiled that way (run st-x-play,
    /// 9 ms a frame) and 262 ms in slot order (run st-y-play, 2 ms).
    slots: BTreeMap<u32, Slot>,
    copies: HashMap<usize, Copy<C>>,
    /// Slots that found no host copy (with the record seen) or whose page
    /// was temporarily unreadable (`None`). In slot order as `slots` is.
    orphans: BTreeMap<u32, Option<Record>>,
    /// View table entry -> slots whose record named it at their last look
    /// (some may name another by now: checked when used).
    by_entry: HashMap<u32, Vec<u32>>,
    /// Table entries freed since the last pass; `None`: not known.
    forgotten: Option<Vec<u32>>,
    /// The old pass's rules, kept for the tests.
    full: bool,
}

impl<C: Clone> Picked<C> {
    pub(crate) fn new(full: bool) -> Self {
        Picked {
            passes: 0,
            slots: BTreeMap::new(),
            copies: HashMap::new(),
            orphans: BTreeMap::new(),
            by_entry: HashMap::new(),
            forgotten: None,
            full,
        }
    }

    /// View table entries were freed (`None`: some were, which is not
    /// known): their slots are looked at next pass. Every heap's pass is
    /// told, though one of them asks.
    pub(crate) fn note_forgotten(&mut self, entries: Option<&[u32]>) {
        match (entries, &mut self.forgotten) {
            (Some(new), Some(kept)) => kept.extend_from_slice(new),
            _ => self.forgotten = None,
        }
    }

    /// The slots this pass looks at again, in order. `changed`: the slots
    /// whose buffer view was written or went since the last pass (and the
    /// entries [`Picked::note_forgotten`] was told of: if it was told it
    /// does not know, all slots are looked at); `all`: every slot that holds a
    /// buffer view; `record`: a slot's record now; `entry`: the table
    /// entry a record names, if it names one.
    pub(crate) fn plan(
        &mut self,
        changed: Vec<u32>,
        all: impl FnOnce() -> Vec<u32>,
        record: impl Fn(u32) -> Option<Record>,
        entry: impl Fn(Record) -> Option<u32>,
    ) -> Vec<u32> {
        let pass = self.passes;
        self.passes += 1;
        let forgotten = self.forgotten.replace(Vec::new());
        if self.full {
            if pass.is_multiple_of(ORPHANS_EVERY) {
                self.clear();
                return all();
            }
            return changed;
        }
        let Some(forgotten) = forgotten else {
            self.clear();
            return all();
        };
        if pass.is_multiple_of(FULL_EVERY) {
            self.clear();
            return all();
        }
        let mut due = changed;
        for e in forgotten {
            if let Some(slots) = self.by_entry.remove(&e) {
                // Only those whose record still names the entry.
                due.extend(
                    slots
                        .into_iter()
                        .filter(|s| self.record_of(*s).is_some_and(|r| entry(r) == Some(e))),
                );
            }
        }
        due.extend(self.slots.iter().filter(|&(&slot, kept)| record(slot) != Some(kept.record)).map(|(&slot, _)| slot));
        let orphans_too = pass.is_multiple_of(ORPHANS_EVERY);
        due.extend(
            self.orphans
                .iter()
                .filter(|&(&slot, &seen)| (orphans_too && seen.is_some()) || record(slot) != seen)
                .map(|(&slot, _)| slot),
        );
        due.sort_unstable();
        due.dedup();
        due
    }

    /// The record seen at slot `slot`'s last look, if it is kept.
    pub(crate) fn record_of(&self, slot: u32) -> Option<Record> {
        self.slots
            .get(&slot)
            .map(|s| s.record)
            .or_else(|| self.orphans.get(&slot).copied().flatten())
    }

    /// Whether `slot` is currently tracked as either a live view or an orphan/unreadable slot.
    pub(crate) fn is_tracked(&self, slot: u32) -> bool {
        self.slots.contains_key(&slot) || self.orphans.contains_key(&slot)
    }

    fn clear(&mut self) {
        self.slots.clear();
        self.copies.clear();
        self.orphans.clear();
        self.by_entry.clear();
    }

    /// What slot `slot` held is let go (it is looked at now).
    pub(crate) fn forget(&mut self, slot: u32) {
        self.orphans.remove(&slot);
        let Some(old) = self.slots.remove(&slot) else {
            return;
        };
        if let Some(copy) = self.copies.get_mut(&old.copy) {
            copy.slots.remove(&slot);
            if copy.slots.is_empty() {
                self.copies.remove(&old.copy);
            } else if old.from <= copy.from || old.to >= copy.to {
                copy.stale = true;
            }
        }
    }

    /// Slot `slot` (with `record`, naming table entry `entry`) reads title
    /// memory `[from, to)` through host copy `copy` (`key`: its identity).
    pub(crate) fn keep(&mut self, slot: u32, key: usize, copy: &C, from: u64, to: u64, record: Record, entry: Option<u32>) {
        self.forget(slot);
        self.note_entry(slot, entry);
        self.slots.insert(slot, Slot { copy: key, from, to, record });
        let c = self.copies.entry(key).or_insert_with(|| Copy {
            copy: copy.clone(),
            slots: HashSet::new(),
            from,
            to,
            stale: false,
        });
        c.slots.insert(slot);
        c.from = c.from.min(from);
        c.to = c.to.max(to);
    }

    /// Slot `slot` holds a buffer view whose memory has no host copy yet
    /// (`Some(record)`), or a tracked slot whose page is temporarily
    /// unreadable (`None`).
    pub(crate) fn orphan(&mut self, slot: u32, record: Option<Record>, entry: Option<u32>) {
        self.forget(slot);
        self.note_entry(slot, entry);
        self.orphans.insert(slot, record);
    }

    fn note_entry(&mut self, slot: u32, entry: Option<u32>) {
        // Only kept with the incremental pass (the old one does not use it).
        if let Some(e) = entry
            && !self.full
        {
            // (Maybe twice: the pass's set of due slots takes it once.)
            self.by_entry.entry(e).or_default().push(slot);
        }
    }

    /// The views kept.
    pub(crate) fn views(&self) -> usize {
        self.slots.len()
    }

    /// Per host copy, the span its views read: `(copy, from, to)`.
    pub(crate) fn spans(&mut self) -> Vec<(C, u64, u64)> {
        if self.full {
            // As the old pass did: from every view, every pass.
            let mut spans: HashMap<usize, (u64, u64)> = HashMap::new();
            for s in self.slots.values() {
                let span = spans.entry(s.copy).or_insert((s.from, s.to));
                span.0 = span.0.min(s.from);
                span.1 = span.1.max(s.to);
            }
            return spans
                .into_iter()
                .filter_map(|(key, (from, to))| Some((self.copies.get(&key)?.copy.clone(), from, to)))
                .collect();
        }
        let slots = &self.slots;
        self.copies
            .values_mut()
            .map(|c| {
                if c.stale {
                    c.stale = false;
                    let (mut from, mut to) = (u64::MAX, 0);
                    for s in c.slots.iter().filter_map(|s| slots.get(s)) {
                        from = from.min(s.from);
                        to = to.max(s.to);
                    }
                    (c.from, c.to) = (from, to);
                }
                (c.copy.clone(), c.from, c.to)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A heap of slots with records, as title memory holds them.
    struct Heap {
        records: HashMap<u32, Record>,
    }

    impl Heap {
        fn record(&self, slot: u32) -> Option<Record> {
            self.records.get(&slot).copied()
        }
    }

    fn entry(r: Record) -> Option<u32> {
        Some(r[1])
    }

    /// One pass: plans, then "looks" at each due slot: a slot reads 16
    /// bytes from `slot * 16` of copy `slot / 4`.
    fn pass(p: &mut Picked<u32>, heap: &Heap, changed: Vec<u32>, forgotten: Vec<u32>) -> Vec<u32> {
        p.note_forgotten(Some(&forgotten));
        let due = p.plan(
            changed,
            || {
                let mut all: Vec<u32> = heap.records.keys().copied().collect();
                all.sort_unstable();
                all
            },
            |s| heap.record(s),
            entry,
        );
        for &slot in &due {
            let Some(record) = heap.record(slot) else {
                p.forget(slot);
                continue;
            };
            let copy = slot / 4;
            let from = u64::from(slot) * 16;
            p.keep(slot, copy as usize, &copy, from, from + 16, record, entry(record));
        }
        due
    }

    fn heap(n: u32) -> Heap {
        Heap {
            records: (0..n).map(|s| (s, [1, 100 + s, 1])).collect(),
        }
    }

    #[test]
    fn only_slots_changed_since_the_last_pass_are_looked_at_again() {
        let mut heap = heap(64);
        let mut p = Picked::new(false);
        // The first pass looks at all of them.
        assert_eq!(pass(&mut p, &heap, vec![], vec![]).len(), 64);
        assert_eq!(p.views(), 64);
        // Nothing changed: nothing is looked at.
        assert!(pass(&mut p, &heap, vec![], vec![]).is_empty());
        // A view written through the API.
        heap.records.insert(5, [1, 500, 1]);
        assert_eq!(pass(&mut p, &heap, vec![5], vec![]), vec![5]);
        // A record copied past the API: found by its words alone.
        heap.records.insert(9, [1, 900, 1]);
        assert_eq!(pass(&mut p, &heap, vec![], vec![]), vec![9]);
        // The resource of entry 117 (slot 17) released: the record is as
        // it was, the slot is looked at all the same; slot 5 no longer
        // names its old entry 105 and is not.
        assert_eq!(pass(&mut p, &heap, vec![], vec![117, 105]), vec![17]);
        // And the next pass leaves them alone again.
        assert!(pass(&mut p, &heap, vec![], vec![]).is_empty());
    }

    #[test]
    fn a_slot_that_went_shrinks_its_copy_span() {
        let mut heap = heap(8);
        let mut p = Picked::new(false);
        pass(&mut p, &heap, vec![], vec![]);
        let span = |p: &mut Picked<u32>, copy: u32| p.spans().into_iter().find(|s| s.0 == copy).map(|s| (s.1, s.2));
        assert_eq!(span(&mut p, 1), Some((64, 128)));
        heap.records.remove(&7);
        pass(&mut p, &heap, vec![7], vec![]);
        assert_eq!(span(&mut p, 1), Some((64, 112)));
        for s in 4..7 {
            heap.records.remove(&s);
        }
        pass(&mut p, &heap, vec![4, 5, 6], vec![]);
        assert_eq!(span(&mut p, 1), None);
        assert_eq!(span(&mut p, 0), Some((0, 64)));
    }

    #[test]
    fn orphans_are_tried_again_every_16_passes_and_all_slots_now_and_then() {
        let heap = heap(4);
        let mut p: Picked<u32> = Picked::new(false);
        let _ = p.plan(vec![], || vec![0, 1, 2, 3], |s| heap.record(s), entry);
        for s in 0..3 {
            p.keep(s, 0, &0, 0, 16, heap.record(s).unwrap(), None);
        }
        p.orphan(3, Some(heap.record(3).unwrap()), None);
        for n in 1..FULL_EVERY {
            let due = p.plan(vec![], || vec![0, 1, 2, 3], |s| heap.record(s), entry);
            let want: Vec<u32> = if n.is_multiple_of(ORPHANS_EVERY) { vec![3] } else { vec![] };
            assert_eq!(due, want, "pass {n}");
        }
        let due = p.plan(vec![], || vec![0, 1, 2, 3], |s| heap.record(s), entry);
        assert_eq!(due, vec![0, 1, 2, 3]);
    }

    #[test]
    fn the_old_pass_looks_at_all_every_16_passes() {
        let heap = heap(4);
        let mut p: Picked<u32> = Picked::new(true);
        for n in 0..40u64 {
            let due = p.plan(vec![2], || vec![0, 1, 2, 3], |s| heap.record(s), entry);
            let want: Vec<u32> = if n.is_multiple_of(ORPHANS_EVERY) { vec![0, 1, 2, 3] } else { vec![2] };
            assert_eq!(due, want, "pass {n}");
        }
    }

    #[test]
    fn descriptor_forget_feeds_marked_pass_when_enabled() {
        assert_eq!(parse_mode(None), 0);
        assert_eq!(parse_mode(Some("")), 0);
        assert_eq!(parse_mode(Some("0")), 0);
        assert_eq!(parse_mode(Some("1")), 1);
        assert_eq!(parse_mode(Some("alt")), 2);

        // Prime `FORGOTTEN` so `descriptor::forget` records entries if enabled.
        let _ = crate::descriptor::take_forgotten();
        let slots = [0u64; 4];
        let handle = slots.as_ptr() as u64;
        let fake_res = 0x7777_1234usize as crate::object::This;
        crate::descriptor::create_srv(std::ptr::null(), fake_res, std::ptr::null(), handle);
        let rec = crate::descriptor::record_at(handle);
        let entry_id = crate::descriptor::record_entry(rec).expect("descriptor table entry");

        let mut p = Picked::new(false);
        let due0 = p.plan(vec![0], || vec![0], |_| Some(rec), crate::descriptor::record_entry);
        assert_eq!(due0, vec![0]);
        p.keep(0, 1, &1u32, 0, 64, rec, Some(entry_id));

        crate::descriptor::forget(fake_res as usize);
        let forgotten = crate::descriptor::take_forgotten().unwrap_or_default();
        if marked_set() {
            assert!(
                forgotten.contains(&entry_id),
                "expected freed entry {entry_id} in take_forgotten() when VICTORY_HEAP_PASS_MARKED is active"
            );
            p.note_forgotten(Some(&forgotten));
            let due1 = p.plan(vec![], || vec![0], |_| Some(rec), crate::descriptor::record_entry);
            assert_eq!(due1, vec![0]);
            if std::env::var("VICTORY_HEAP_PASS_MARKED").as_deref() == Ok("1") {
                assert!(marked());
            }
        }
    }

    #[test]
    fn marked_pass_cuts_slot_scans_and_span_rebuilds_on_phase10_world_scale() {
        const N_SLOTS: u32 = 81_000;
        const SLOTS_PER_COPY: u32 = 20;
        const PASSES: u64 = 64;
        const MUTATIONS_PER_PASS: u32 = 32;

        let mut records_full: Vec<Record> = (0..N_SLOTS).map(|s| [1, 1000 + s, 1]).collect();
        let mut records_marked = records_full.clone();
        let all_slots: Vec<u32> = (0..N_SLOTS).collect();

        let mut p_full: Picked<u32> = Picked::new(true);
        let mut p_marked: Picked<u32> = Picked::new(false);

        let mut full_scans_total = 0u64;
        let mut full_scans_steady = 0u64;
        let mut marked_scans_total = 0u64;
        let mut marked_scans_steady = 0u64;
        let mut full_steady_us = 0u128;
        let mut marked_steady_us = 0u128;

        for pass_idx in 0..PASSES {
            let mut changed = Vec::new();
            if pass_idx > 0 {
                for m in 0..MUTATIONS_PER_PASS {
                    let slot = ((pass_idx as u32 * 97 + m * 251) % N_SLOTS) as u32;
                    let generation = (pass_idx as u32) + 2;
                    records_full[slot as usize] = [1, 1000 + slot, generation];
                    records_marked[slot as usize] = [1, 1000 + slot, generation];
                    changed.push(slot);
                }
                changed.sort_unstable();
                changed.dedup();
            }

            let t0 = std::time::Instant::now();
            let due_f = p_full.plan(changed.clone(), || all_slots.clone(), |s| Some(records_full[s as usize]), entry);
            for &s in &due_f {
                let r = records_full[s as usize];
                let copy = s / SLOTS_PER_COPY;
                let from = u64::from(s) * 16;
                p_full.keep(s, copy as usize, &copy, from, from + 16, r, entry(r));
            }
            let mut spans_f = p_full.spans();
            spans_f.sort_unstable();
            let dt_f = t0.elapsed().as_micros();

            let t1 = std::time::Instant::now();
            p_marked.note_forgotten(Some(&[]));
            let due_m = p_marked.plan(changed, || all_slots.clone(), |s| Some(records_marked[s as usize]), entry);
            for &s in &due_m {
                let r = records_marked[s as usize];
                let copy = s / SLOTS_PER_COPY;
                let from = u64::from(s) * 16;
                p_marked.keep(s, copy as usize, &copy, from, from + 16, r, entry(r));
            }
            let mut spans_m = p_marked.spans();
            spans_m.sort_unstable();
            let dt_m = t1.elapsed().as_micros();

            assert_eq!(spans_f, spans_m, "span mismatch at pass {pass_idx}");
            full_scans_total += due_f.len() as u64;
            marked_scans_total += due_m.len() as u64;
            if pass_idx > 0 {
                full_scans_steady += due_f.len() as u64;
                marked_scans_steady += due_m.len() as u64;
                full_steady_us += dt_f;
                marked_steady_us += dt_m;
            }
        }

        eprintln!(
            "heap_pass phase10 scale ({N_SLOTS} slots, {PASSES} passes): full_total_scans={full_scans_total} marked_total_scans={marked_scans_total} full_steady_scans={full_scans_steady} marked_steady_scans={marked_scans_steady} full_steady_us={full_steady_us} marked_steady_us={marked_steady_us}"
        );
        assert!(marked_scans_steady < full_scans_steady / 10);
        assert!(marked_scans_total < full_scans_total / 3);
    }
}
