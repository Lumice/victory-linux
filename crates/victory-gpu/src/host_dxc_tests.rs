fn dxbc_chunks(bytes: &[u8]) -> Option<Vec<[u8; 4]>> {
    let u32_at = |at: usize| -> Option<usize> {
        let b: [u8; 4] = bytes.get(at..at + 4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b) as usize)
    };
    if bytes.len() < 32 || bytes.get(..4) != Some(b"DXBC") || u32_at(24) != Some(bytes.len()) {
        return None;
    }
    let count = u32_at(28)?;
    let table_end = 32usize.checked_add(count.checked_mul(4)?)?;
    if table_end > bytes.len() {
        return None;
    }
    let mut fourccs = Vec::with_capacity(count);
    for i in 0..count {
        let off = u32_at(32 + i * 4)?;
        let fourcc: [u8; 4] = bytes.get(off..off + 4)?.try_into().ok()?;
        fourccs.push(fourcc);
    }
    Some(fourccs)
}

#[test]
fn dxc_target_maps_sm5_profiles_to_sm6() {
    assert_eq!(super::dxc_target("cs_5_1"), "cs_6_0");
    assert_eq!(super::dxc_target("vs_5_1"), "vs_6_0");
    assert_eq!(super::dxc_target("ps_5_1"), "ps_6_0");
    assert_eq!(super::dxc_target("cs_6_0"), "cs_6_0");
    assert_eq!(super::dxc_target("ps_6_6"), "ps_6_6");
}

#[test]
fn dxbc_chunk_parser_reads_rts0_and_dxil_fourccs() {
    let mut blob = vec![0u8; 56];
    let total = (blob.len() as u32).to_le_bytes();
    blob[0..4].copy_from_slice(b"DXBC");
    blob[24..28].copy_from_slice(&total);
    blob[28..32].copy_from_slice(&2u32.to_le_bytes());
    blob[32..36].copy_from_slice(&40u32.to_le_bytes());
    blob[36..40].copy_from_slice(&48u32.to_le_bytes());
    blob[40..44].copy_from_slice(b"RTS0");
    blob[48..52].copy_from_slice(b"DXIL");
    let chunks = dxbc_chunks(&blob).expect("valid synthetic DXBC header");
    assert_eq!(chunks, vec![*b"RTS0", *b"DXIL"]);
}

#[test]
fn compile_hlsl_produces_rts0_and_dxil_for_rwbyteaddressbuffer() {
    const SRC: &str = "#define RS \"UAV(u0)\"\nRWByteAddressBuffer b : register(u0);\n[RootSignature(RS)]\n[numthreads(1, 1, 1)]\nvoid main() { b.Store(0, b.Load(0) + 1u); }\n";
    let Some(toolchain) = super::dxc_toolchain() else {
        return;
    };
    let bytes = super::compile_hlsl(SRC, "dxc test", "main", "cs_5_1")
        .expect("dxcompiler.dll must compile RWByteAddressBuffer with [RootSignature]");
    let chunks = dxbc_chunks(&bytes).expect("DXC output must be a valid DXBC container");
    assert!(chunks.contains(b"RTS0"), "missing RTS0 root signature chunk: {chunks:?}");
    assert!(chunks.contains(b"DXIL"), "missing DXIL chunk: {chunks:?}");
    if toolchain._dxil != 0 {
        assert_ne!(&bytes[4..20], &[0u8; 16], "dxil.dll must sign the DXIL container");
    }
}

#[test]
fn fence_wait_logs_timeout_slices_until_signalled() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use windows::Win32::System::Threading::CreateEventW;
    // SAFETY: creates an unnamed auto-reset Win32 event owned by this test.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let done = AtomicU64::new(0);
    let mut slices = 0usize;
    // SAFETY: `event` is a valid Win32 event created above.
    let code = unsafe {
        super::wait_fence_event_with(
            event,
            1,
            1,
            || done.load(Ordering::Relaxed),
            |_, value| {
                assert_eq!(value, 0);
                slices += 1;
                if slices >= 2 {
                    done.store(1, Ordering::Relaxed);
                }
            },
        )
    };
    assert_eq!(code, 0);
    assert_eq!(slices, 2);
    // SAFETY: closes the test event handle.
    unsafe {
        let _ = windows_sys::Win32::Foundation::CloseHandle(event.0);
    }
}

#[test]
fn fence_wait_treats_u64_max_as_device_removal_not_completion() {
    use windows::Win32::System::Threading::CreateEventW;
    for initially_signalled in [false, true] {
        // SAFETY: creates an unnamed auto-reset Win32 event owned by this test.
        let Ok(event) = (unsafe { CreateEventW(None, false, initially_signalled, None) }) else {
            return;
        };
        let mut slices = 0usize;
        // SAFETY: `event` is a valid Win32 event created above.
        let code = unsafe {
            super::wait_fence_event_with(
                event,
                1,
                1,
                || u64::MAX,
                |_, _| slices += 1,
            )
        };
        assert_ne!(code, 0, "u64::MAX fence sentinel must not report WAIT_OK");
        assert_eq!(slices, 0);
        // SAFETY: closes the test event handle.
        unsafe {
            let _ = windows_sys::Win32::Foundation::CloseHandle(event.0);
        }
    }
}

#[test]
fn write_mapped_writes_committed_pages_and_skips_unmapped_holes() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };
    const PAGE: usize = 4096;
    // SAFETY: private allocation released at the end of the test.
    let dst =
        unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as *mut u8;
    assert!(!dst.is_null());
    // Commit page 0 and page 2, leaving page 1 unmapped (reserved).
    // SAFETY: pages inside the reservation just allocated.
    unsafe {
        assert_eq!(VirtualAlloc(dst.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE), dst.cast());
        assert_eq!(
            VirtualAlloc(dst.add(2 * PAGE).cast(), PAGE, MEM_COMMIT, PAGE_READWRITE),
            dst.add(2 * PAGE).cast()
        );
    }
    let mut src = vec![0u8; 3 * PAGE];
    src[..PAGE].fill(0x11);
    src[PAGE..2 * PAGE].fill(0x22);
    src[2 * PAGE..].fill(0x33);
    super::write_mapped(dst, src.as_ptr(), src.len());
    // SAFETY: pages 0 and 2 are committed read-write.
    unsafe {
        assert!(std::slice::from_raw_parts(dst, PAGE).iter().all(|&b| b == 0x11));
        assert!(
            std::slice::from_raw_parts(dst.add(2 * PAGE), PAGE)
                .iter()
                .all(|&b| b == 0x33)
        );
        assert_ne!(VirtualFree(dst.cast(), 0, MEM_RELEASE), 0);
    }
}

#[test]
fn copy_mapped_preserves_overlapping_forward_title_copy() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    // SAFETY: private RW allocation released at the end of the test.
    let buf = unsafe {
        VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
    } as *mut u8;
    assert!(!buf.is_null());
    // SAFETY: committed 3 pages.
    unsafe {
        std::slice::from_raw_parts_mut(buf, PAGE).fill(0xAA);
        std::slice::from_raw_parts_mut(buf.add(PAGE), PAGE).fill(0xBB);
        std::slice::from_raw_parts_mut(buf.add(2 * PAGE), PAGE).fill(0xCC);
        super::copy_mapped(buf.add(PAGE), buf, 2 * PAGE, true);
        assert!(std::slice::from_raw_parts(buf.add(PAGE), PAGE).iter().all(|&b| b == 0xAA));
        assert!(
            std::slice::from_raw_parts(buf.add(2 * PAGE), PAGE)
                .iter()
                .all(|&b| b == 0xBB)
        );
        assert_ne!(VirtualFree(buf.cast(), 0, MEM_RELEASE), 0);
    }
}

#[test]
fn copy_mapped_overlapping_forward_title_copy_skips_unmapped_dst_tail() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    // SAFETY: private 3-page reservation with only pages 0..2 committed, released below.
    let buf = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_READWRITE) }
        as *mut u8;
    assert!(!buf.is_null());
    unsafe {
        assert!(!VirtualAlloc(buf.cast(), 2 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::slice::from_raw_parts_mut(buf, PAGE).fill(0xAA);
        std::slice::from_raw_parts_mut(buf.add(PAGE), PAGE).fill(0xBB);
        super::copy_mapped(buf.add(PAGE), buf, 2 * PAGE, true);
        assert!(std::slice::from_raw_parts(buf, PAGE).iter().all(|&b| b == 0xAA));
        assert!(std::slice::from_raw_parts(buf.add(PAGE), PAGE).iter().all(|&b| b == 0xBB));
        assert_ne!(VirtualFree(buf.cast(), 0, MEM_RELEASE), 0);
    }
}

#[test]
fn copy_mapped_nonoverlapping_title_copy_skips_unmapped_dst_tail() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree,
    };
    const PAGE: usize = 4096;
    // SAFETY: private 2-page reservation with only page 0 committed, released below.
    let dst = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) }
        as *mut u8;
    assert!(!dst.is_null());
    let src = vec![0x99u8; 2 * PAGE];
    // SAFETY: page 0 is committed RW; page 1 stays reserved.
    unsafe {
        assert!(!VirtualAlloc(dst.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::slice::from_raw_parts_mut(dst, PAGE).fill(0x55);
        super::copy_mapped(dst, src.as_ptr(), 2 * PAGE, true);
        if super::copy_dst_check() {
            assert!(std::slice::from_raw_parts(dst, PAGE).iter().all(|&b| b == 0x55));
        }
        assert_ne!(VirtualFree(dst.cast(), 0, MEM_RELEASE), 0);
    }
}

#[test]
fn fast_read_and_write_mapped_recover_across_unmapped_holes() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    const PAGE: usize = 4096;
    // SAFETY: 2-page reservations with page 0 committed RW and page 1 reserved (unmapped hole).
    unsafe {
        let src = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
        let dst = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) as *mut u8;
        assert!(!src.is_null() && !dst.is_null());
        assert!(!VirtualAlloc(src.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        assert!(!VirtualAlloc(dst.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
        std::slice::from_raw_parts_mut(src, PAGE).fill(0xAA);
        let mut out = vec![0x55u8; 2 * PAGE];
        super::copy_mapped(out.as_mut_ptr(), src, 2 * PAGE, false);
        assert!(out[..PAGE].iter().all(|&b| b == 0xAA));
        assert!(out[PAGE..].iter().all(|&b| b == 0));
        assert!(!super::read_into_now(src, &mut out));

        let write_src = vec![0xBBu8; 2 * PAGE];
        super::write_mapped(dst, write_src.as_ptr(), 2 * PAGE);
        assert!(std::slice::from_raw_parts(dst, PAGE).iter().all(|&b| b == 0xBB));

        // Guard-page violation inside COPY_RECOVERY must recover cleanly.
        let mut old = 0u32;
        assert_ne!(VirtualProtect(src.cast(), PAGE, PAGE_READWRITE | PAGE_GUARD, &mut old), 0);
        assert!(!crate::watch::try_copy_bytes(out.as_mut_ptr(), src, PAGE));

        assert_ne!(VirtualFree(src.cast(), 0, MEM_RELEASE), 0);
        assert_ne!(VirtualFree(dst.cast(), 0, MEM_RELEASE), 0);
    }
}

#[test]
fn wine_read_writes_skip_unmapped_holes() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const K64: usize = 64 << 10;
    // SAFETY: private 3x64KiB reservation with first and third 64 KiB pages committed.
    unsafe {
        let base =
            VirtualAlloc(std::ptr::null(), 3 * K64, MEM_RESERVE, PAGE_READWRITE).cast::<u8>();
        assert!(!base.is_null());
        for at in [0, 2 * K64] {
            assert!(
                !VirtualAlloc(base.add(at).cast(), K64, MEM_COMMIT, PAGE_READWRITE).is_null()
            );
        }
        let host: Vec<u8> = (0..3 * K64).map(|i| (i % 251) as u8).collect();
        super::write_mapped_non_inproc(
            base,
            host.as_ptr(),
            host.len(),
            crate::watch::on_wine(),
            true,
        );
        assert_eq!(std::slice::from_raw_parts(base, K64), &host[..K64]);
        assert_eq!(
            std::slice::from_raw_parts(base.add(2 * K64), K64),
            &host[2 * K64..]
        );
        assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
    }
}
