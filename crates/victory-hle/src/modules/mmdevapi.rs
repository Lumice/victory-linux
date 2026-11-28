//! Silent, event-paced render endpoint for hosts without a spatial audio device.
//! Enabled explicitly by VICTORY_VIRTUAL_AUDIO=1 for offline compatibility testing.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::too_many_arguments)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::mem::offset_of;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, missing, put};
use crate::{HleModule, hle_export};

const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const E_NOTFOUND: HRESULT = 0x8007_0490_u32 as i32;
const AUDCLNT_E_NOT_STOPPED: HRESULT = 0x8889_0005_u32 as i32;
const AUDCLNT_E_UNSUPPORTED_FORMAT: HRESULT = 0x8889_0008_u32 as i32;
const SPTLAUDCLNT_E_DESTROYED: HRESULT = 0x8889_0100_u32 as i32;
const SPTLAUDCLNT_E_OUT_OF_ORDER: HRESULT = 0x8889_0101_u32 as i32;
const SPTLAUDCLNT_E_RESOURCES_INVALIDATED: HRESULT = 0x8889_0102_u32 as i32;
const SPTLAUDCLNT_E_NO_MORE_OBJECTS: HRESULT = 0x8889_0103_u32 as i32;
const SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED: HRESULT = 0x8889_0104_u32 as i32;
const SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE: HRESULT = 0x8889_0107_u32 as i32;
const SPTLAUDCLNT_E_STREAM_NOT_STOPPED: HRESULT = 0x8889_010A_u32 as i32;
const SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE: HRESULT = 0x8889_010B_u32 as i32;
const SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE: HRESULT = 0x8889_010C_u32 as i32;

const CLSCTX_INPROC_SERVER: u32 = 1;
const E_RENDER: u32 = 0;
const E_ALL: u32 = 2;
const DEVICE_STATE_ACTIVE: u32 = 1;
const ENDPOINT_FORM_FACTOR_SPEAKERS: u32 = 1;
const VT_UI4: u16 = 19;
const VT_BLOB: u16 = 0x41;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

const AUDIO_OBJECT_TYPE_NONE: u32 = 0;
const AUDIO_OBJECT_TYPE_DYNAMIC: u32 = 0x0000_0001;
const AUDIO_OBJECT_TYPE_FRONT_LEFT: u32 = 0x0000_0002;
const AUDIO_OBJECT_TYPE_FRONT_RIGHT: u32 = 0x0000_0004;
const AUDIO_OBJECT_TYPE_FRONT_CENTER: u32 = 0x0000_0008;
const AUDIO_OBJECT_TYPE_LOW_FREQUENCY: u32 = 0x0000_0010;
const AUDIO_OBJECT_TYPE_SIDE_LEFT: u32 = 0x0000_0020;
const AUDIO_OBJECT_TYPE_SIDE_RIGHT: u32 = 0x0000_0040;
const AUDIO_OBJECT_TYPE_BACK_LEFT: u32 = 0x0000_0080;
const AUDIO_OBJECT_TYPE_BACK_RIGHT: u32 = 0x0000_0100;
const AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT: u32 = 0x0000_0200;
const AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT: u32 = 0x0000_0400;
const AUDIO_OBJECT_TYPE_TOP_BACK_LEFT: u32 = 0x0000_0800;
const AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT: u32 = 0x0000_1000;
const AUDIO_OBJECT_TYPE_BOTTOM_FRONT_LEFT: u32 = 0x0000_2000;
const AUDIO_OBJECT_TYPE_BOTTOM_FRONT_RIGHT: u32 = 0x0000_4000;
const AUDIO_OBJECT_TYPE_BOTTOM_BACK_LEFT: u32 = 0x0000_8000;
const AUDIO_OBJECT_TYPE_BOTTOM_BACK_RIGHT: u32 = 0x0001_0000;
const AUDIO_OBJECT_TYPE_BACK_CENTER: u32 = 0x0002_0000;
const AUDIO_OBJECT_TYPE_ALL_STATIC: u32 = 0x0003_FFFE;

/// Spatial audio render quantum: 256 frames per buffer at 48 kHz (5.333... ms exact,
/// 16 ms per 3 quanta) for steady real-time audio buffer pacing without clock drift.
const SPATIAL_FRAMES: u32 = 256;
const SPATIAL_SAMPLE_RATE: u64 = 48_000;
const MIN_PACER_GAP: Duration = Duration::from_millis(1);
const ENDPOINT_ID_UTF16: &[u16] = &[
    b'v' as u16, b'i' as u16, b'c' as u16, b't' as u16, b'o' as u16, b'r' as u16, b'y' as u16,
    b'-' as u16, b'c' as u16, b'o' as u16, b'n' as u16, b's' as u16, b'o' as u16, b'l' as u16,
    b'e' as u16, b'-' as u16, b'a' as u16, b'u' as u16, b'd' as u16, b'i' as u16, b'o' as u16, 0,
];

const IID_IUNKNOWN: Guid = Guid::new(
    0x0000_0000,
    0x0000,
    0x0000,
    [0xc0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46],
);
const CLSID_MMDEVICE_ENUMERATOR: Guid = Guid::new(
    0xbcde_0395,
    0xe52f,
    0x467c,
    [0x8e, 0x3d, 0xc4, 0x57, 0x92, 0x91, 0x69, 0x2e],
);
const IID_IMMDEVICE_ENUMERATOR: Guid = Guid::new(
    0xa956_64d2,
    0x9614,
    0x4f35,
    [0xa7, 0x46, 0xde, 0x8d, 0xb6, 0x36, 0x17, 0xe6],
);
const IID_IMMDEVICE_COLLECTION: Guid = Guid::new(
    0x0bd7_a1be,
    0x7a1a,
    0x44db,
    [0x83, 0x97, 0xcc, 0x53, 0x92, 0x38, 0x7b, 0x5e],
);
const IID_IMMDEVICE: Guid = Guid::new(
    0xd666_063f,
    0x1587,
    0x4e43,
    [0x81, 0xf1, 0xb9, 0x48, 0xe8, 0x07, 0x36, 0x3f],
);
const IID_IPROPERTY_STORE: Guid = Guid::new(
    0x886d_8eeb,
    0x8cf2,
    0x4446,
    [0x8d, 0x02, 0xcd, 0xba, 0x1d, 0xbd, 0xcf, 0x99],
);
const IID_IAUDIO_CLIENT: Guid = Guid::new(
    0x1cb9_ad4c,
    0xdbfa,
    0x4c32,
    [0xb1, 0x78, 0xc2, 0xf5, 0x68, 0xa7, 0x03, 0xb2],
);
const IID_ISPATIAL_AUDIO_CLIENT: Guid = Guid::new(
    0xbbf8_e066,
    0xaaaa,
    0x49be,
    [0x9a, 0x4d, 0xfd, 0x2a, 0x85, 0x8e, 0xa2, 0x7f],
);
const IID_IAUDIO_FORMAT_ENUMERATOR: Guid = Guid::new(
    0xdcda_a858,
    0x895a,
    0x4a22,
    [0xa5, 0xeb, 0x67, 0xbd, 0xa5, 0x06, 0x09, 0x6d],
);
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE: Guid = Guid::new(
    0xfeaa_f403,
    0xc1d8,
    0x450d,
    [0xaa, 0x05, 0xe0, 0xcc, 0xee, 0x75, 0x02, 0xa8],
);
const IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM: Guid = Guid::new(
    0xbab5_f473,
    0xb423,
    0x477b,
    [0x85, 0xf5, 0xb5, 0xa3, 0x32, 0xa0, 0x41, 0x53],
);
const IID_ISPATIAL_AUDIO_OBJECT_BASE: Guid = Guid::new(
    0xcce0_b8f2,
    0x8d4d,
    0x4efb,
    [0xa8, 0xcf, 0x3d, 0x6e, 0xcf, 0x1c, 0x30, 0xe0],
);
const IID_ISPATIAL_AUDIO_OBJECT: Guid = Guid::new(
    0xdde2_8967,
    0x521b,
    0x46e5,
    [0x8f, 0x00, 0xbd, 0x6f, 0x2b, 0xc8, 0xab, 0x1d],
);
const PKEY_AUDIO_ENDPOINT_FORM_FACTOR_FMTID: Guid = Guid::new(
    0x1da5_d803,
    0xd492,
    0x4edd,
    [0x8c, 0x23, 0xe0, 0xc0, 0xff, 0xee, 0x7f, 0x0e],
);
const KSDATAFORMAT_SUBTYPE_IEEE_FLOAT: Guid = Guid::new(
    0x0000_0003,
    0x0000,
    0x0010,
    [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
);

#[repr(C, packed(1))]
#[derive(Clone, Copy)]
struct WaveFormatEx {
    wFormatTag: u16,
    nChannels: u16,
    nSamplesPerSec: u32,
    nAvgBytesPerSec: u32,
    nBlockAlign: u16,
    wBitsPerSample: u16,
    cbSize: u16,
}

#[repr(C, packed(1))]
#[derive(Clone, Copy)]
struct WaveFormatExtensible {
    format: WaveFormatEx,
    valid_bits_per_sample: u16,
    channel_mask: u32,
    sub_format: Guid,
}

static STATIC_OBJECT_FORMAT: WaveFormatEx = WaveFormatEx {
    wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
    nChannels: 1,
    nSamplesPerSec: 48_000,
    nAvgBytesPerSec: 192_000,
    nBlockAlign: 4,
    wBitsPerSample: 32,
    cbSize: 0,
};

const MIX_FORMAT: WaveFormatEx = WaveFormatEx {
    wFormatTag: WAVE_FORMAT_IEEE_FLOAT,
    nChannels: 2,
    nSamplesPerSec: 48_000,
    nAvgBytesPerSec: 384_000,
    nBlockAlign: 8,
    wBitsPerSample: 32,
    cbSize: 0,
};

#[repr(C)]
struct PropertyKey {
    fmtid: Guid,
    pid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PropVariantBlob {
    vt: u16,
    r1: u16,
    r2: u16,
    r3: u16,
    cb_size: u32,
    _pad: u32,
    p_blob_data: *const c_void,
}

#[repr(C)]
struct PropVariantUi4 {
    vt: u16,
    r1: u16,
    r2: u16,
    r3: u16,
    ul_val: u32,
    _pad: [u32; 3],
}

#[repr(C, packed(1))]
#[derive(Clone, Copy)]
struct SpatialAudioActivationParams {
    object_format: *const WaveFormatEx,
    static_object_type_mask: u32,
    min_dynamic_object_count: u32,
    max_dynamic_object_count: u32,
    category: u32,
    event_handle: *mut c_void,
    notify_object: *mut c_void,
}

#[repr(C, packed(1))]
#[derive(Clone, Copy)]
struct SpatialAudioActivationParams2 {
    object_format: *const WaveFormatEx,
    static_object_type_mask: u32,
    min_dynamic_object_count: u32,
    max_dynamic_object_count: u32,
    category: u32,
    event_handle: *mut c_void,
    notify_object: *mut c_void,
    options: u32,
}

const _: () = assert!(size_of::<WaveFormatEx>() == 18);
const _: () = assert!(align_of::<WaveFormatEx>() == 1);
const _: () = assert!(offset_of!(WaveFormatEx, wFormatTag) == 0);
const _: () = assert!(offset_of!(WaveFormatEx, nChannels) == 2);
const _: () = assert!(offset_of!(WaveFormatEx, nSamplesPerSec) == 4);
const _: () = assert!(offset_of!(WaveFormatEx, nAvgBytesPerSec) == 8);
const _: () = assert!(offset_of!(WaveFormatEx, nBlockAlign) == 12);
const _: () = assert!(offset_of!(WaveFormatEx, wBitsPerSample) == 14);
const _: () = assert!(offset_of!(WaveFormatEx, cbSize) == 16);

const _: () = assert!(size_of::<WaveFormatExtensible>() == 40);
const _: () = assert!(align_of::<WaveFormatExtensible>() == 1);
const _: () = assert!(offset_of!(WaveFormatExtensible, format) == 0);
const _: () = assert!(offset_of!(WaveFormatExtensible, valid_bits_per_sample) == 18);
const _: () = assert!(offset_of!(WaveFormatExtensible, channel_mask) == 20);
const _: () = assert!(offset_of!(WaveFormatExtensible, sub_format) == 24);

const _: () = assert!(size_of::<PropVariantBlob>() == 24);
const _: () = assert!(offset_of!(PropVariantBlob, cb_size) == 8);
const _: () = assert!(offset_of!(PropVariantBlob, p_blob_data) == 16);
const _: () = assert!(size_of::<PropVariantUi4>() == 24);
const _: () = assert!(offset_of!(PropVariantUi4, ul_val) == 8);

const _: () = assert!(size_of::<SpatialAudioActivationParams>() == 0x28);
const _: () = assert!(align_of::<SpatialAudioActivationParams>() == 1);
const _: () = assert!(offset_of!(SpatialAudioActivationParams, object_format) == 0x00);
const _: () = assert!(offset_of!(SpatialAudioActivationParams, static_object_type_mask) == 0x08);
const _: () = assert!(offset_of!(SpatialAudioActivationParams, min_dynamic_object_count) == 0x0c);
const _: () = assert!(offset_of!(SpatialAudioActivationParams, max_dynamic_object_count) == 0x10);
const _: () = assert!(offset_of!(SpatialAudioActivationParams, category) == 0x14);
const _: () = assert!(offset_of!(SpatialAudioActivationParams, event_handle) == 0x18);
const _: () = assert!(offset_of!(SpatialAudioActivationParams, notify_object) == 0x20);

const _: () = assert!(size_of::<SpatialAudioActivationParams2>() == 0x2c);
const _: () = assert!(align_of::<SpatialAudioActivationParams2>() == 1);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, object_format) == 0x00);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, static_object_type_mask) == 0x08);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, min_dynamic_object_count) == 0x0c);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, max_dynamic_object_count) == 0x10);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, category) == 0x14);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, event_handle) == 0x18);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, notify_object) == 0x20);
const _: () = assert!(offset_of!(SpatialAudioActivationParams2, options) == 0x28);

type Out = *mut *mut c_void;

#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: valid live COM instance allocated by `Instance::create`.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release_instance<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: valid live COM instance allocated by `Instance::create`.
    let prev = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel);
    let left = prev - 1;
    if left == 0 {
        // SAFETY: last reference released; created via `Box::into_raw`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn query_interface_for<T>(
    this: *mut Instance<T>,
    riid: *const Guid,
    out: Out,
    supported: &[Guid],
) -> HRESULT {
    if out.is_null() || riid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller passed a valid out pointer.
    unsafe { out.write(std::ptr::null_mut()) };
    // SAFETY: checked non-null `riid`.
    let requested = unsafe { std::ptr::read_unaligned(riid) };
    if requested == IID_IUNKNOWN || supported.contains(&requested) {
        add_ref_instance(this);
        // SAFETY: checked non-null `out`.
        unsafe { out.write(this.cast()) };
        return S_OK;
    }
    E_NOINTERFACE
}

// Virtual IMMDeviceEnumerator

struct DeviceEnumerator;

extern "system" fn enumerator_qi(this: *mut Instance<DeviceEnumerator>, riid: *const Guid, out: Out) -> HRESULT {
    query_interface_for(this, riid, out, &[IID_IMMDEVICE_ENUMERATOR])
}

extern "system" fn enumerator_enum_audio_endpoints(
    _: *mut Instance<DeviceEnumerator>,
    data_flow: u32,
    state_mask: u32,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let has_render = (data_flow == E_RENDER || data_flow == E_ALL) && (state_mask & DEVICE_STATE_ACTIVE) != 0;
    let count = u32::from(has_render);
    put(
        out,
        Instance::create(
            Object::new("IMMDeviceCollection", &COLLECTION_VTABLE),
            DeviceCollection { count },
        ),
    )
}

extern "system" fn enumerator_get_default_audio_endpoint(
    _: *mut Instance<DeviceEnumerator>,
    data_flow: u32,
    _role: u32,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    if data_flow != E_RENDER {
        // SAFETY: checked non-null `out`.
        unsafe { out.write(std::ptr::null_mut()) };
        return E_NOTFOUND;
    }
    put(out, create_virtual_device())
}

extern "system" fn enumerator_get_device(
    _: *mut Instance<DeviceEnumerator>,
    id: *const u16,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: out is a writable result pointer; id is a NUL-terminated endpoint ID.
    unsafe {
        out.write(std::ptr::null_mut());
        if id.is_null() {
            return E_POINTER;
        }
        for (index, expected) in ENDPOINT_ID_UTF16.iter().enumerate() {
            if id.add(index).read_unaligned() != *expected {
                return E_NOTFOUND;
            }
        }
    }
    put(out, create_virtual_device())
}

extern "system" fn enumerator_register_callback(
    _: *mut Instance<DeviceEnumerator>,
    client: *mut c_void,
) -> HRESULT {
    // The fixed virtual device has no changes to report.
    if client.is_null() { E_POINTER } else { S_OK }
}

extern "system" fn enumerator_unregister_callback(
    _: *mut Instance<DeviceEnumerator>,
    client: *mut c_void,
) -> HRESULT {
    if client.is_null() { E_POINTER } else { S_OK }
}

static ENUMERATOR_VTABLE: Methods<8> = Methods([
    enumerator_qi as *const (),
    add_ref_instance::<DeviceEnumerator> as *const (),
    release_instance::<DeviceEnumerator> as *const (),
    enumerator_enum_audio_endpoints as *const (),
    enumerator_get_default_audio_endpoint as *const (),
    enumerator_get_device as *const (),
    enumerator_register_callback as *const (),
    enumerator_unregister_callback as *const (),
]);

/// Creates a virtual console `IMMDeviceEnumerator` COM object with refcount 1.
pub(crate) fn create_virtual_enumerator() -> *mut c_void {
    Instance::create(Object::new("IMMDeviceEnumerator", &ENUMERATOR_VTABLE), DeviceEnumerator)
}

// Virtual IMMDeviceCollection

struct DeviceCollection {
    count: u32,
}

extern "system" fn collection_qi(this: *mut Instance<DeviceCollection>, riid: *const Guid, out: Out) -> HRESULT {
    query_interface_for(this, riid, out, &[IID_IMMDEVICE_COLLECTION])
}

extern "system" fn collection_get_count(this: *mut Instance<DeviceCollection>, count: *mut u32) -> HRESULT {
    // SAFETY: valid `DeviceCollection` instance.
    let n = unsafe { &*this }.state.count;
    put(count, n)
}

extern "system" fn collection_item(
    this: *mut Instance<DeviceCollection>,
    index: u32,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: valid `DeviceCollection` instance.
    let count = unsafe { &*this }.state.count;
    if index >= count {
        // SAFETY: checked non-null `out`.
        unsafe { out.write(std::ptr::null_mut()) };
        return E_INVALIDARG;
    }
    put(out, create_virtual_device())
}

static COLLECTION_VTABLE: Methods<5> = Methods([
    collection_qi as *const (),
    add_ref_instance::<DeviceCollection> as *const (),
    release_instance::<DeviceCollection> as *const (),
    collection_get_count as *const (),
    collection_item as *const (),
]);

// Virtual IMMDevice

struct Device;

fn create_virtual_device() -> *mut c_void {
    Instance::create(Object::new("IMMDevice", &DEVICE_VTABLE), Device)
}

extern "system" fn device_qi(this: *mut Instance<Device>, riid: *const Guid, out: Out) -> HRESULT {
    query_interface_for(this, riid, out, &[IID_IMMDEVICE])
}

extern "system" fn device_activate(
    _: *mut Instance<Device>,
    iid: *const Guid,
    _cls_ctx: u32,
    _activation_params: *const c_void,
    out: Out,
) -> HRESULT {
    if out.is_null() || iid.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null `out` and `iid`.
    unsafe { out.write(std::ptr::null_mut()) };
    // SAFETY: checked non-null `iid`.
    let requested = unsafe { *iid };
    if requested == IID_IAUDIO_CLIENT {
        return put(
            out,
            Instance::create(Object::new("IAudioClient", &AUDIO_CLIENT_VTABLE), AudioClient),
        );
    }
    if requested == IID_ISPATIAL_AUDIO_CLIENT {
        return put(
            out,
            Instance::create(
                Object::new("ISpatialAudioClient", &SPATIAL_CLIENT_VTABLE),
                SpatialAudioClient,
            ),
        );
    }
    E_NOINTERFACE
}

extern "system" fn device_open_property_store(
    _: *mut Instance<Device>,
    _stgm_access: u32,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    put(
        out,
        Instance::create(Object::new("IPropertyStore", &PROP_STORE_VTABLE), PropertyStore),
    )
}

extern "system" fn device_get_id(_: *mut Instance<Device>, ppstr_id: *mut *mut u16) -> HRESULT {
    if ppstr_id.is_null() {
        return E_INVALIDARG;
    }
    let bytes = size_of_val(ENDPOINT_ID_UTF16);
    let mem = platform::co_task_mem_alloc(bytes).cast::<u16>();
    if mem.is_null() {
        // SAFETY: checked non-null `ppstr_id`.
        unsafe { ppstr_id.write(std::ptr::null_mut()) };
        return E_OUTOFMEMORY;
    }
    // SAFETY: `mem` points to `bytes` freshly allocated bytes from CoTaskMemAlloc.
    unsafe {
        std::ptr::copy_nonoverlapping(ENDPOINT_ID_UTF16.as_ptr(), mem, ENDPOINT_ID_UTF16.len());
        ppstr_id.write(mem);
    }
    S_OK
}

extern "system" fn device_get_state(_: *mut Instance<Device>, pdw_state: *mut u32) -> HRESULT {
    put(pdw_state, DEVICE_STATE_ACTIVE)
}

static DEVICE_VTABLE: Methods<7> = Methods([
    device_qi as *const (),
    add_ref_instance::<Device> as *const (),
    release_instance::<Device> as *const (),
    device_activate as *const (),
    device_open_property_store as *const (),
    device_get_id as *const (),
    device_get_state as *const (),
]);

// Virtual IPropertyStore

struct PropertyStore;

extern "system" fn prop_store_qi(this: *mut Instance<PropertyStore>, riid: *const Guid, out: Out) -> HRESULT {
    query_interface_for(this, riid, out, &[IID_IPROPERTY_STORE])
}

extern "system" fn prop_store_get_count(_: *mut Instance<PropertyStore>, c_props: *mut u32) -> HRESULT {
    put(c_props, 1)
}

extern "system" fn prop_store_get_at(
    _: *mut Instance<PropertyStore>,
    index: u32,
    key: *mut PropertyKey,
) -> HRESULT {
    if index != 0 {
        return E_INVALIDARG;
    }
    if key.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the caller provides storage for a PROPERTYKEY.
    unsafe { key.write(PropertyKey { fmtid: PKEY_AUDIO_ENDPOINT_FORM_FACTOR_FMTID, pid: 0 }) };
    S_OK
}

extern "system" fn prop_store_get_value(
    _: *mut Instance<PropertyStore>,
    key: *const PropertyKey,
    pv: *mut PropVariantUi4,
) -> HRESULT {
    if key.is_null() || pv.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null `key` and `pv`.
    unsafe {
        std::ptr::write_bytes(pv, 0, 1);
        let requested = &*key;
        if requested.fmtid == PKEY_AUDIO_ENDPOINT_FORM_FACTOR_FMTID && requested.pid == 0 {
            pv.write(PropVariantUi4 {
                vt: VT_UI4,
                r1: 0,
                r2: 0,
                r3: 0,
                ul_val: ENDPOINT_FORM_FACTOR_SPEAKERS,
                _pad: [0; 3],
            });
        }
    }
    S_OK
}

extern "system" fn prop_store_set_value(
    _: *mut Instance<PropertyStore>,
    _key: *const PropertyKey,
    _pv: *const PropVariantUi4,
) -> HRESULT {
    E_NOTIMPL
}

extern "system" fn prop_store_commit(_: *mut Instance<PropertyStore>) -> HRESULT {
    E_NOTIMPL
}

static PROP_STORE_VTABLE: Methods<8> = Methods([
    prop_store_qi as *const (),
    add_ref_instance::<PropertyStore> as *const (),
    release_instance::<PropertyStore> as *const (),
    prop_store_get_count as *const (),
    prop_store_get_at as *const (),
    prop_store_get_value as *const (),
    prop_store_set_value as *const (),
    prop_store_commit as *const (),
]);

// Virtual IAudioClient (guest reads GetMixFormat + Release)

struct AudioClient;

extern "system" fn audio_client_qi(this: *mut Instance<AudioClient>, riid: *const Guid, out: Out) -> HRESULT {
    query_interface_for(this, riid, out, &[IID_IAUDIO_CLIENT])
}

extern "system" fn audio_client_get_mix_format(
    _: *mut Instance<AudioClient>,
    pp_format: *mut *mut WaveFormatEx,
) -> HRESULT {
    if pp_format.is_null() {
        return E_INVALIDARG;
    }
    let mem = platform::co_task_mem_alloc(size_of::<WaveFormatEx>()).cast::<WaveFormatEx>();
    if mem.is_null() {
        // SAFETY: checked non-null `pp_format`.
        unsafe { pp_format.write(std::ptr::null_mut()) };
        return E_OUTOFMEMORY;
    }
    // SAFETY: `mem` points to `size_of::<WaveFormatEx>()` bytes from CoTaskMemAlloc.
    unsafe {
        std::ptr::write_unaligned(mem, MIX_FORMAT);
        pp_format.write(mem);
    }
    S_OK
}

static AUDIO_CLIENT_VTABLE: Methods<15> = Methods([
    audio_client_qi as *const (),
    add_ref_instance::<AudioClient> as *const (),
    release_instance::<AudioClient> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
    audio_client_get_mix_format as *const (),
    missing::<9> as *const (),
    missing::<10> as *const (),
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
]);

fn write_out<T>(out: *mut T, value: T) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked non-null; caller provides writable storage for `T`.
    unsafe { out.write(value) };
    S_OK
}

fn validate_object_format(ptr: *const WaveFormatEx) -> Result<usize, HRESULT> {
    if ptr.is_null() {
        return Err(E_POINTER);
    }
    // SAFETY: checked non-null; `read_unaligned` handles packed or odd-aligned caller buffers.
    let fmt = unsafe { std::ptr::read_unaligned(ptr) };
    let tag = fmt.wFormatTag;
    let channels = fmt.nChannels;
    let samples_per_sec = fmt.nSamplesPerSec;
    let avg_bytes_per_sec = fmt.nAvgBytesPerSec;
    let block_align = fmt.nBlockAlign;
    let bits_per_sample = fmt.wBitsPerSample;
    let cb_size = fmt.cbSize;

    if channels != 1
        || samples_per_sec != 48_000
        || avg_bytes_per_sec != 192_000
        || block_align != 4
        || bits_per_sample != 32
    {
        return Err(AUDCLNT_E_UNSUPPORTED_FORMAT);
    }

    match tag {
        WAVE_FORMAT_IEEE_FLOAT if cb_size == 0 => Ok(block_align as usize),
        WAVE_FORMAT_EXTENSIBLE if cb_size == 22 => {
            // SAFETY: `WAVE_FORMAT_EXTENSIBLE` with `cbSize == 22` carries a 40-byte `WaveFormatExtensible`.
            let ext = unsafe { std::ptr::read_unaligned(ptr.cast::<WaveFormatExtensible>()) };
            let valid_bits = ext.valid_bits_per_sample;
            let sub_format = ext.sub_format;
            if valid_bits == 32 && sub_format == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT {
                Ok(block_align as usize)
            } else {
                Err(AUDCLNT_E_UNSUPPORTED_FORMAT)
            }
        }
        _ => Err(AUDCLNT_E_UNSUPPORTED_FORMAT),
    }
}

// Virtual IAudioFormatEnumerator

struct FormatEnumerator;

extern "system" fn format_enum_qi(
    this: *mut Instance<FormatEnumerator>,
    riid: *const Guid,
    out: Out,
) -> HRESULT {
    query_interface_for(this, riid, out, &[IID_IAUDIO_FORMAT_ENUMERATOR])
}

extern "system" fn format_enum_get_count(_: *mut Instance<FormatEnumerator>, count: *mut u32) -> HRESULT {
    write_out(count, 1)
}

extern "system" fn format_enum_get_format(
    _: *mut Instance<FormatEnumerator>,
    index: u32,
    out: *mut *const WaveFormatEx,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    if index != 0 {
        // SAFETY: checked non-null `out`.
        unsafe { out.write(std::ptr::null()) };
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null `out`.
    unsafe { out.write(&raw const STATIC_OBJECT_FORMAT) };
    S_OK
}

static FORMAT_ENUM_VTABLE: Methods<5> = Methods([
    format_enum_qi as *const (),
    add_ref_instance::<FormatEnumerator> as *const (),
    release_instance::<FormatEnumerator> as *const (),
    format_enum_get_count as *const (),
    format_enum_get_format as *const (),
]);

// Virtual ISpatialAudioClient

struct SpatialAudioClient;

extern "system" fn spatial_client_qi(
    this: *mut Instance<SpatialAudioClient>,
    riid: *const Guid,
    out: Out,
) -> HRESULT {
    query_interface_for(this, riid, out, &[IID_ISPATIAL_AUDIO_CLIENT])
}

/// Speaker positions in right-handed audio coordinates (`X` right, `Y` up, `Z` back).
/// Every returned vector is non-zero so callers normalizing speaker directions never divide by zero.
fn static_object_coords(kind: u32) -> Option<(f32, f32, f32)> {
    match kind {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => Some((-0.707_106_77, 0.0, -0.707_106_77)),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => Some((0.707_106_77, 0.0, -0.707_106_77)),
        AUDIO_OBJECT_TYPE_FRONT_CENTER => Some((0.0, 0.0, -1.0)),
        AUDIO_OBJECT_TYPE_LOW_FREQUENCY => Some((0.0, -1.0, -1.0)),
        AUDIO_OBJECT_TYPE_SIDE_LEFT => Some((-1.0, 0.0, 0.0)),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT => Some((1.0, 0.0, 0.0)),
        AUDIO_OBJECT_TYPE_BACK_LEFT => Some((-0.707_106_77, 0.0, 0.707_106_77)),
        AUDIO_OBJECT_TYPE_BACK_RIGHT => Some((0.707_106_77, 0.0, 0.707_106_77)),
        AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT => Some((-0.577_350_26, 0.577_350_26, -0.577_350_26)),
        AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT => Some((0.577_350_26, 0.577_350_26, -0.577_350_26)),
        AUDIO_OBJECT_TYPE_TOP_BACK_LEFT => Some((-0.577_350_26, 0.577_350_26, 0.577_350_26)),
        AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT => Some((0.577_350_26, 0.577_350_26, 0.577_350_26)),
        AUDIO_OBJECT_TYPE_BOTTOM_FRONT_LEFT => Some((-0.577_350_26, -0.577_350_26, -0.577_350_26)),
        AUDIO_OBJECT_TYPE_BOTTOM_FRONT_RIGHT => Some((0.577_350_26, -0.577_350_26, -0.577_350_26)),
        AUDIO_OBJECT_TYPE_BOTTOM_BACK_LEFT => Some((-0.577_350_26, -0.577_350_26, 0.577_350_26)),
        AUDIO_OBJECT_TYPE_BOTTOM_BACK_RIGHT => Some((0.577_350_26, -0.577_350_26, 0.577_350_26)),
        AUDIO_OBJECT_TYPE_BACK_CENTER => Some((0.0, 0.0, 1.0)),
        _ => None,
    }
}

extern "system" fn spatial_client_get_static_object_position(
    _: *mut Instance<SpatialAudioClient>,
    kind: u32,
    x: *mut f32,
    y: *mut f32,
    z: *mut f32,
) -> HRESULT {
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    if kind.count_ones() != 1 || (kind & AUDIO_OBJECT_TYPE_ALL_STATIC) == 0 {
        return E_INVALIDARG;
    }
    let Some((px, py, pz)) = static_object_coords(kind) else {
        return E_INVALIDARG;
    };
    // SAFETY: checked non-null `x`, `y`, and `z`.
    unsafe {
        x.write(px);
        y.write(py);
        z.write(pz);
    }
    S_OK
}

extern "system" fn spatial_client_get_native_mask(
    _: *mut Instance<SpatialAudioClient>,
    mask: *mut u32,
) -> HRESULT {
    // Stereo static beds (FrontLeft | FrontRight).
    write_out(mask, AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT)
}

extern "system" fn spatial_client_get_max_dynamic(
    _: *mut Instance<SpatialAudioClient>,
    value: *mut u32,
) -> HRESULT {
    write_out(value, 0)
}

extern "system" fn spatial_client_get_format_enumerator(
    _: *mut Instance<SpatialAudioClient>,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    write_out(
        out,
        Instance::create(
            Object::new("IAudioFormatEnumerator", &FORMAT_ENUM_VTABLE),
            FormatEnumerator,
        ),
    )
}

extern "system" fn spatial_client_get_max_frame_count(
    _: *mut Instance<SpatialAudioClient>,
    object_format: *const WaveFormatEx,
    frame_count: *mut u32,
) -> HRESULT {
    if frame_count.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked non-null `frame_count`.
    unsafe { frame_count.write(0) };
    match validate_object_format(object_format) {
        Ok(_) => {
            // SAFETY: checked non-null `frame_count`.
            unsafe { frame_count.write(SPATIAL_FRAMES) };
            S_OK
        }
        Err(hr) => hr,
    }
}

extern "system" fn spatial_client_is_format_supported(
    _: *mut Instance<SpatialAudioClient>,
    object_format: *const WaveFormatEx,
) -> HRESULT {
    match validate_object_format(object_format) {
        Ok(_) => S_OK,
        Err(hr) => hr,
    }
}

extern "system" fn spatial_client_is_stream_available(
    _: *mut Instance<SpatialAudioClient>,
    stream_uuid: *const Guid,
    auxiliary_info: *const c_void,
) -> HRESULT {
    if stream_uuid.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked non-null `stream_uuid`.
    let requested = unsafe { std::ptr::read_unaligned(stream_uuid) };
    if requested != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
        && requested != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
    {
        return SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE;
    }
    if !auxiliary_info.is_null() {
        // SAFETY: caller passed a non-null PROPVARIANT pointer; `vt` is its leading `u16`.
        let vt = unsafe { std::ptr::read_unaligned(auxiliary_info.cast::<u16>()) };
        if vt != 0 {
            return E_INVALIDARG;
        }
    }
    S_OK
}

extern "system" fn spatial_client_activate_stream(
    _: *mut Instance<SpatialAudioClient>,
    activation_params: *const PropVariantBlob,
    riid: *const Guid,
    out: Out,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null `out`.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    if activation_params.is_null() || riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked non-null `riid`.
    let requested = unsafe { std::ptr::read_unaligned(riid) };
    if requested != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM
        && requested != IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE
        && requested != IID_IUNKNOWN
    {
        return E_NOINTERFACE;
    }
    // SAFETY: checked non-null `activation_params`.
    let pv = unsafe { std::ptr::read_unaligned(activation_params) };
    if pv.vt != VT_BLOB || pv.p_blob_data.is_null() {
        return E_INVALIDARG;
    }
    let Ok(cb_size) = usize::try_from(pv.cb_size) else {
        return E_INVALIDARG;
    };
    let params = if cb_size == size_of::<SpatialAudioActivationParams>() {
        // SAFETY: `cb_size == size_of::<SpatialAudioActivationParams>()` and non-null `p_blob_data`.
        unsafe { std::ptr::read_unaligned(pv.p_blob_data.cast::<SpatialAudioActivationParams>()) }
    } else if cb_size == size_of::<SpatialAudioActivationParams2>() {
        // SAFETY: `cb_size == size_of::<SpatialAudioActivationParams2>()` and non-null `p_blob_data`.
        let params2 =
            unsafe { std::ptr::read_unaligned(pv.p_blob_data.cast::<SpatialAudioActivationParams2>()) };
        let options = params2.options;
        if options != 0 {
            return E_INVALIDARG;
        }
        SpatialAudioActivationParams {
            object_format: params2.object_format,
            static_object_type_mask: params2.static_object_type_mask,
            min_dynamic_object_count: params2.min_dynamic_object_count,
            max_dynamic_object_count: params2.max_dynamic_object_count,
            category: params2.category,
            event_handle: params2.event_handle,
            notify_object: params2.notify_object,
        }
    } else {
        return E_INVALIDARG;
    };

    let object_format = params.object_format;
    if object_format.is_null() {
        return E_INVALIDARG;
    }
    let bytes_per_frame = match validate_object_format(object_format) {
        Ok(n) => n,
        Err(hr) => return hr,
    };

    let static_mask = params.static_object_type_mask;
    if (static_mask & !AUDIO_OBJECT_TYPE_ALL_STATIC) != 0 {
        return E_INVALIDARG;
    }
    let min_dynamic = params.min_dynamic_object_count;
    let max_dynamic = params.max_dynamic_object_count;
    if min_dynamic > max_dynamic {
        return E_INVALIDARG;
    }
    if static_mask == 0 && max_dynamic == 0 {
        return E_INVALIDARG;
    }
    if min_dynamic > 0 {
        return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
    }

    let event_handle = params.event_handle;
    if event_handle.is_null() || event_handle == (-1isize) as *mut c_void {
        return E_INVALIDARG;
    }
    let Some(dup) = platform::duplicate_event(event_handle) else {
        tracing::warn!("mmdevapi: duplicating SpatialAudio stream event handle failed");
        return E_INVALIDARG;
    };

    let stream = Instance::create(
        Object::new("ISpatialAudioObjectRenderStream", &STREAM_VTABLE),
        RenderStream {
            event: Arc::new(dup),
            pacer: Mutex::new(None),
            shared: Arc::new(StreamShared {
                bytes_per_frame,
                allowed_static_mask: static_mask,
                state: Mutex::new(StreamState::default()),
            }),
            active_workers: Arc::new(AtomicUsize::new(0)),
            peak_workers: Arc::new(AtomicUsize::new(0)),
        },
    );
    write_out(out, stream)
}

static SPATIAL_CLIENT_VTABLE: Methods<11> = Methods([
    spatial_client_qi as *const (),
    add_ref_instance::<SpatialAudioClient> as *const (),
    release_instance::<SpatialAudioClient> as *const (),
    spatial_client_get_static_object_position as *const (),
    spatial_client_get_native_mask as *const (),
    spatial_client_get_max_dynamic as *const (),
    spatial_client_get_format_enumerator as *const (),
    spatial_client_get_max_frame_count as *const (),
    spatial_client_is_format_supported as *const (),
    spatial_client_is_stream_available as *const (),
    spatial_client_activate_stream as *const (),
]);

// Virtual ISpatialAudioObjectRenderStream

fn spatial_tick_offset(tick: u64) -> Duration {
    let nanos = (tick as u128) * (SPATIAL_FRAMES as u128) * 1_000_000_000_u128
        / (SPATIAL_SAMPLE_RATE as u128);
    Duration::new((nanos / 1_000_000_000) as u64, (nanos % 1_000_000_000) as u32)
}

fn next_pacer_deadline(origin: Instant, tick: u64, now: Instant) -> (Instant, u64, Instant) {
    let next_tick = tick.saturating_add(1);
    let candidate = origin
        .checked_add(spatial_tick_offset(next_tick))
        .filter(|deadline| {
            deadline
                .checked_duration_since(now)
                .is_some_and(|gap| gap >= MIN_PACER_GAP)
        });
    if let Some(deadline) = candidate {
        (origin, next_tick, deadline)
    } else {
        (now, 1, now + spatial_tick_offset(1))
    }
}

struct WorkerActiveGuard {
    active: Arc<AtomicUsize>,
}

impl WorkerActiveGuard {
    fn enter(active: Arc<AtomicUsize>, peak: &AtomicUsize) -> Self {
        let current = active.fetch_add(1, Ordering::AcqRel) + 1;
        peak.fetch_max(current, Ordering::AcqRel);
        Self { active }
    }
}

impl Drop for WorkerActiveGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
    }
}

struct Pacer {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl Pacer {
    fn stop_and_join(&mut self) {
        let (lock, cvar) = &*self.stop;
        {
            let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
        }
        cvar.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for Pacer {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

#[derive(Default)]
struct StreamState {
    started: bool,
    updating: bool,
    destroyed: bool,
    generation: u64,
    active_static_mask: u32,
}

struct StreamShared {
    bytes_per_frame: usize,
    allowed_static_mask: u32,
    state: Mutex<StreamState>,
}

struct RenderStream {
    event: Arc<platform::OwnedEvent>,
    pacer: Mutex<Option<Pacer>>,
    shared: Arc<StreamShared>,
    active_workers: Arc<AtomicUsize>,
    peak_workers: Arc<AtomicUsize>,
}

impl Drop for RenderStream {
    fn drop(&mut self) {
        // Keep `self.pacer` locked across `stop_and_join` so the worker exits before
        // `event` closes and workers never overlap, then transition shared stream state.
        let mut guard = self.pacer.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut pacer) = guard.take() {
            pacer.stop_and_join();
        }
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.destroyed = true;
            state.started = false;
            state.updating = false;
            state.generation = state.generation.wrapping_add(1);
            state.active_static_mask = 0;
        }
        drop(guard);
    }
}

extern "system" fn stream_qi(
    this: *mut Instance<RenderStream>,
    riid: *const Guid,
    out: Out,
) -> HRESULT {
    query_interface_for(
        this,
        riid,
        out,
        &[
            IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM,
            IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE,
        ],
    )
}

extern "system" fn stream_get_available_dynamic(
    _: *mut Instance<RenderStream>,
    value: *mut u32,
) -> HRESULT {
    write_out(value, 0)
}

extern "system" fn stream_get_service(
    _: *mut Instance<RenderStream>,
    riid: *const Guid,
    out: Out,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null `out`.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    if riid.is_null() || out.is_null() {
        return E_POINTER;
    }
    E_NOINTERFACE
}

extern "system" fn stream_start(this: *mut Instance<RenderStream>) -> HRESULT {
    // SAFETY: valid `RenderStream` instance.
    let stream = unsafe { &*this }.state();
    let mut guard = stream.pacer.lock().unwrap_or_else(|e| e.into_inner());
    {
        let mut state = stream.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.started {
            return AUDCLNT_E_NOT_STOPPED;
        }
        // Mark started before spawning so any immediate event wakeup sees valid stream state.
        state.started = true;
        state.updating = false;
    }
    let stop = Arc::new((Mutex::new(false), Condvar::new()));
    let stop_worker = Arc::clone(&stop);
    let event = Arc::clone(&stream.event);
    let active_workers = Arc::clone(&stream.active_workers);
    let peak_workers = Arc::clone(&stream.peak_workers);
    let handle = std::thread::Builder::new()
        .name("victory-spatial-audio".into())
        .spawn(move || {
            let _active_guard = WorkerActiveGuard::enter(active_workers, &peak_workers);
            let _timer_guard = platform::TimerResolutionGuard::ms1();
            let (lock, cvar) = &*stop_worker;

            {
                let stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                if *stopped {
                    return;
                }
            }
            event.signal();

            let mut origin = Instant::now();
            let mut tick = 1u64;
            let mut next = origin + spatial_tick_offset(tick);

            loop {
                {
                    let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while !*stopped {
                        match next.checked_duration_since(Instant::now()) {
                            Some(wait) if !wait.is_zero() => {
                                let (new_guard, _) = cvar
                                    .wait_timeout(stopped, wait)
                                    .unwrap_or_else(|e| e.into_inner());
                                stopped = new_guard;
                            }
                            _ => break,
                        }
                    }
                    if *stopped {
                        break;
                    }
                }
                event.signal();
                (origin, tick, next) = next_pacer_deadline(origin, tick, Instant::now());
            }
        });
    match handle {
        Ok(thread) => {
            static STARTED: std::sync::Once = std::sync::Once::new();
            STARTED.call_once(|| {
                tracing::info!(
                    frames = SPATIAL_FRAMES,
                    "MMDeviceEnumerator: virtual spatial audio stream started"
                );
            });
            *guard = Some(Pacer {
                stop,
                thread: Some(thread),
            });
            S_OK
        }
        Err(error) => {
            let mut state = stream.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.started = false;
            tracing::warn!(%error, "mmdevapi: failed to spawn spatial audio pacer thread");
            E_OUTOFMEMORY
        }
    }
}

extern "system" fn stream_stop(this: *mut Instance<RenderStream>) -> HRESULT {
    // SAFETY: valid `RenderStream` instance.
    let stream = unsafe { &*this }.state();
    // Hold `stream.pacer` across `stop_and_join` to serialize Stop/Start/Reset/Drop.
    let mut guard = stream.pacer.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut pacer) = guard.take() {
        pacer.stop_and_join();
    }
    {
        let mut state = stream.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.started = false;
        state.updating = false;
    }
    drop(guard);
    S_OK
}

extern "system" fn stream_reset(this: *mut Instance<RenderStream>) -> HRESULT {
    // SAFETY: valid `RenderStream` instance.
    let stream = unsafe { &*this }.state();
    let _pacer_guard = stream.pacer.lock().unwrap_or_else(|e| e.into_inner());
    let mut state = stream.shared.state.lock().unwrap_or_else(|e| e.into_inner());
    if state.started {
        return SPTLAUDCLNT_E_STREAM_NOT_STOPPED;
    }
    state.generation = state.generation.wrapping_add(1);
    state.active_static_mask = 0;
    S_OK
}

extern "system" fn stream_begin_updating(
    this: *mut Instance<RenderStream>,
    available_dynamic: *mut u32,
    frame_count_per_buffer: *mut u32,
) -> HRESULT {
    if available_dynamic.is_null() || frame_count_per_buffer.is_null() {
        return E_POINTER;
    }
    // SAFETY: valid `RenderStream` instance.
    let stream = unsafe { &*this }.state();
    {
        let mut state = stream.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.started || state.updating {
            return SPTLAUDCLNT_E_OUT_OF_ORDER;
        }
        state.updating = true;
    }
    static FIRST_UPDATE: std::sync::Once = std::sync::Once::new();
    FIRST_UPDATE.call_once(|| {
        tracing::info!(
            frames = SPATIAL_FRAMES,
            "MMDeviceEnumerator: virtual spatial audio first update cycle"
        );
    });
    // SAFETY: checked non-null `available_dynamic` and `frame_count_per_buffer`.
    unsafe {
        available_dynamic.write(0);
        frame_count_per_buffer.write(SPATIAL_FRAMES);
    }
    S_OK
}

extern "system" fn stream_end_updating(this: *mut Instance<RenderStream>) -> HRESULT {
    // SAFETY: valid `RenderStream` instance.
    let stream = unsafe { &*this }.state();
    let mut state = stream.shared.state.lock().unwrap_or_else(|e| e.into_inner());
    if !state.started || !state.updating {
        return SPTLAUDCLNT_E_OUT_OF_ORDER;
    }
    state.updating = false;
    S_OK
}

extern "system" fn stream_activate_object(
    this: *mut Instance<RenderStream>,
    object_type: u32,
    out: Out,
) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked non-null `out`.
    unsafe { out.write(std::ptr::null_mut()) };
    // SAFETY: valid `RenderStream` instance.
    let stream = unsafe { &*this }.state();
    let mut state = stream.shared.state.lock().unwrap_or_else(|e| e.into_inner());
    if !state.started || !state.updating {
        return SPTLAUDCLNT_E_OUT_OF_ORDER;
    }
    if object_type == AUDIO_OBJECT_TYPE_DYNAMIC {
        return SPTLAUDCLNT_E_NO_MORE_OBJECTS;
    }
    if object_type == AUDIO_OBJECT_TYPE_NONE
        || object_type.count_ones() != 1
        || (object_type & AUDIO_OBJECT_TYPE_ALL_STATIC) == 0
    {
        return E_INVALIDARG;
    }
    if (object_type & stream.shared.allowed_static_mask) == 0 {
        return SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE;
    }
    if (state.active_static_mask & object_type) != 0 {
        return SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE;
    }
    let byte_len = (SPATIAL_FRAMES as usize) * stream.shared.bytes_per_frame;
    let Some(buffer) = RawAudioBuffer::alloc_zeroed(byte_len) else {
        return E_OUTOFMEMORY;
    };
    state.active_static_mask |= object_type;
    let generation = state.generation;
    drop(state);
    write_out(
        out,
        Instance::create(
            Object::new("ISpatialAudioObject", &OBJECT_VTABLE),
            SpatialAudioObject {
                stream: Arc::clone(&stream.shared),
                generation,
                object_type,
                local_active: AtomicBool::new(true),
                buffer,
            },
        ),
    )
}

impl<T> Instance<T> {
    fn state(&self) -> &T {
        &self.state
    }
}

static STREAM_VTABLE: Methods<11> = Methods([
    stream_qi as *const (),
    add_ref_instance::<RenderStream> as *const (),
    release_instance::<RenderStream> as *const (),
    stream_get_available_dynamic as *const (),
    stream_get_service as *const (),
    stream_start as *const (),
    stream_stop as *const (),
    stream_reset as *const (),
    stream_begin_updating as *const (),
    stream_end_updating as *const (),
    stream_activate_object as *const (),
]);

// Virtual ISpatialAudioObject

struct RawAudioBuffer {
    ptr: NonNull<u8>,
    len: usize,
}

impl RawAudioBuffer {
    const ALIGN: usize = 16;

    fn layout(len: usize) -> Option<Layout> {
        if len == 0 {
            return None;
        }
        Layout::from_size_align(len, Self::ALIGN).ok()
    }

    fn alloc_zeroed(len: usize) -> Option<Self> {
        let layout = Self::layout(len)?;
        // SAFETY: `layout` has non-zero size (`len >= 1`) and 16-byte alignment.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw)?;
        Some(Self { ptr, len })
    }

    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    fn len(&self) -> usize {
        self.len
    }
}

impl Drop for RawAudioBuffer {
    fn drop(&mut self) {
        if let Some(layout) = Self::layout(self.len) {
            // SAFETY: `self.ptr` was allocated via `alloc_zeroed(layout)` and is
            // exclusively owned until the owning `SpatialAudioObject` drops.
            unsafe { dealloc(self.ptr.as_ptr(), layout) };
        }
    }
}

// SAFETY: `RawAudioBuffer` exclusively owns its heap allocation and holds no thread-affine state.
unsafe impl Send for RawAudioBuffer {}
// SAFETY: `RawAudioBuffer` exposes the raw base pointer directly without forming `&mut` or
// `Box` references, and the allocation remains valid until final COM `Release`.
unsafe impl Sync for RawAudioBuffer {}

struct SpatialAudioObject {
    stream: Arc<StreamShared>,
    generation: u64,
    object_type: u32,
    local_active: AtomicBool,
    buffer: RawAudioBuffer,
}

impl SpatialAudioObject {
    fn check_updatable(&self, state: &StreamState) -> Result<(), HRESULT> {
        if state.destroyed {
            return Err(SPTLAUDCLNT_E_DESTROYED);
        }
        if self.generation != state.generation {
            return Err(SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
        }
        if !self.local_active.load(Ordering::Acquire) || !state.started || !state.updating {
            return Err(SPTLAUDCLNT_E_OUT_OF_ORDER);
        }
        Ok(())
    }
}

impl Drop for SpatialAudioObject {
    fn drop(&mut self) {
        let mut state = self.stream.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.generation == state.generation && self.local_active.load(Ordering::Acquire) {
            state.active_static_mask &= !self.object_type;
        }
    }
}

extern "system" fn object_qi(
    this: *mut Instance<SpatialAudioObject>,
    riid: *const Guid,
    out: Out,
) -> HRESULT {
    query_interface_for(
        this,
        riid,
        out,
        &[IID_ISPATIAL_AUDIO_OBJECT, IID_ISPATIAL_AUDIO_OBJECT_BASE],
    )
}

extern "system" fn object_get_buffer(
    this: *mut Instance<SpatialAudioObject>,
    buffer: *mut *mut u8,
    buffer_length: *mut u32,
) -> HRESULT {
    if !buffer.is_null() {
        // SAFETY: checked non-null `buffer`.
        unsafe { buffer.write(std::ptr::null_mut()) };
    }
    if !buffer_length.is_null() {
        // SAFETY: checked non-null `buffer_length`.
        unsafe { buffer_length.write(0) };
    }
    if buffer.is_null() || buffer_length.is_null() {
        return E_POINTER;
    }
    // SAFETY: valid `SpatialAudioObject` instance.
    let obj = unsafe { &*this }.state();
    {
        let state = obj.stream.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(hr) = obj.check_updatable(&state) {
            return hr;
        }
    }
    let ptr = obj.buffer.as_mut_ptr();
    let len = obj.buffer.len() as u32;
    // SAFETY: checked non-null `buffer` and `buffer_length`.
    unsafe {
        buffer.write(ptr);
        buffer_length.write(len);
    }
    S_OK
}

extern "system" fn object_set_end_of_stream(
    this: *mut Instance<SpatialAudioObject>,
    frame_count: u32,
) -> HRESULT {
    // SAFETY: valid `SpatialAudioObject` instance.
    let obj = unsafe { &*this }.state();
    let mut state = obj.stream.state.lock().unwrap_or_else(|e| e.into_inner());
    if let Err(hr) = obj.check_updatable(&state) {
        return hr;
    }
    if frame_count > SPATIAL_FRAMES {
        return E_INVALIDARG;
    }
    obj.local_active.store(false, Ordering::Release);
    state.active_static_mask &= !obj.object_type;
    S_OK
}

extern "system" fn object_is_active(
    this: *mut Instance<SpatialAudioObject>,
    is_active: *mut i32,
) -> HRESULT {
    if is_active.is_null() {
        return E_POINTER;
    }
    // SAFETY: valid `SpatialAudioObject` instance.
    let obj = unsafe { &*this }.state();
    let state = obj.stream.state.lock().unwrap_or_else(|e| e.into_inner());
    let active = obj.local_active.load(Ordering::Acquire)
        && !state.destroyed
        && obj.generation == state.generation
        && state.started;
    write_out(is_active, i32::from(active))
}

extern "system" fn object_get_audio_object_type(
    this: *mut Instance<SpatialAudioObject>,
    object_type: *mut u32,
) -> HRESULT {
    if object_type.is_null() {
        return E_POINTER;
    }
    // SAFETY: valid `SpatialAudioObject` instance.
    let kind = unsafe { &*this }.state().object_type;
    write_out(object_type, kind)
}

extern "system" fn object_set_position(
    this: *mut Instance<SpatialAudioObject>,
    x: f32,
    y: f32,
    z: f32,
) -> HRESULT {
    // SAFETY: valid `SpatialAudioObject` instance.
    let obj = unsafe { &*this }.state();
    {
        let state = obj.stream.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(hr) = obj.check_updatable(&state) {
            return hr;
        }
    }
    if !x.is_finite() || !y.is_finite() || !z.is_finite() {
        return E_INVALIDARG;
    }
    if (obj.object_type & AUDIO_OBJECT_TYPE_ALL_STATIC) != 0 {
        return SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED;
    }
    S_OK
}

extern "system" fn object_set_volume(
    this: *mut Instance<SpatialAudioObject>,
    volume: f32,
) -> HRESULT {
    // SAFETY: valid `SpatialAudioObject` instance.
    let obj = unsafe { &*this }.state();
    {
        let state = obj.stream.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Err(hr) = obj.check_updatable(&state) {
            return hr;
        }
    }
    if volume.is_nan() || !(0.0..=1.0).contains(&volume) {
        return E_INVALIDARG;
    }
    S_OK
}

static OBJECT_VTABLE: Methods<9> = Methods([
    object_qi as *const (),
    add_ref_instance::<SpatialAudioObject> as *const (),
    release_instance::<SpatialAudioObject> as *const (),
    object_get_buffer as *const (),
    object_set_end_of_stream as *const (),
    object_is_active as *const (),
    object_get_audio_object_type as *const (),
    object_set_position as *const (),
    object_set_volume as *const (),
]);

#[cfg(windows)]
mod platform {
    use std::ffi::c_void;

    use windows_sys::Win32::Foundation::{
        CloseHandle, DuplicateHandle, GetHandleInformation, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Media::{TIMERR_NOERROR, timeBeginPeriod, timeEndPeriod};
    use windows_sys::Win32::System::Threading::{EVENT_MODIFY_STATE, GetCurrentProcess, SetEvent};

    use super::{Guid, HRESULT};
    use crate::modules::files::host;

    pub(super) struct TimerResolutionGuard(bool);

    impl TimerResolutionGuard {
        pub(super) fn ms1() -> Self {
            // SAFETY: `timeBeginPeriod(1)` requests 1 ms OS timer resolution and is paired
            // with `timeEndPeriod(1)` in `Drop` only when it returns `TIMERR_NOERROR`.
            let active = unsafe { timeBeginPeriod(1) == TIMERR_NOERROR };
            Self(active)
        }
    }

    impl Drop for TimerResolutionGuard {
        fn drop(&mut self) {
            if self.0 {
                // SAFETY: paired with the successful `timeBeginPeriod(1)` in `ms1()`.
                unsafe {
                    let _ = timeEndPeriod(1);
                }
            }
        }
    }

    pub(super) struct OwnedEvent {
        handle: HANDLE,
        #[cfg(test)]
        counter: Option<std::sync::Arc<std::sync::atomic::AtomicUsize>>,
        #[cfg(test)]
        timestamps: Option<std::sync::Arc<std::sync::Mutex<Vec<std::time::Instant>>>>,
    }

    // SAFETY: Win32 event handles can be signaled from any thread and closed once.
    unsafe impl Send for OwnedEvent {}
    // SAFETY: SetEvent is thread-safe on Win32 event handles.
    unsafe impl Sync for OwnedEvent {}

    impl OwnedEvent {
        #[cfg(test)]
        pub(super) fn for_test(
            counter: std::sync::Arc<std::sync::atomic::AtomicUsize>,
            timestamps: Option<std::sync::Arc<std::sync::Mutex<Vec<std::time::Instant>>>>,
        ) -> Self {
            use windows_sys::Win32::System::Threading::CreateEventW;
            // SAFETY: creating an auto-reset Win32 event for unit tests.
            let handle = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
            assert!(!handle.is_null(), "CreateEventW failed");
            Self {
                handle,
                counter: Some(counter),
                timestamps,
            }
        }

        pub(super) fn signal(&self) {
            #[cfg(test)]
            if let Some(stamps) = &self.timestamps {
                stamps
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(std::time::Instant::now());
            }
            // SAFETY: `self.handle` is our duplicated handle with `EVENT_MODIFY_STATE`.
            unsafe {
                let _ = SetEvent(self.handle);
            }
            #[cfg(test)]
            if let Some(counter) = &self.counter {
                counter.fetch_add(1, std::sync::atomic::Ordering::Release);
            }
        }
    }

    impl Drop for OwnedEvent {
        fn drop(&mut self) {
            // SAFETY: `self.handle` is owned exclusively by this wrapper.
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }

    #[repr(C)]
    struct UnicodeString {
        length: u16,
        maximum_length: u16,
        buffer: *const u16,
    }

    fn is_event_handle(handle: HANDLE) -> bool {
        const OBJECT_TYPE_INFORMATION: i32 = 2;
        const EVENT_UTF16: [u16; 5] = [
            b'E' as u16,
            b'v' as u16,
            b'e' as u16,
            b'n' as u16,
            b't' as u16,
        ];

        let mut buf = [0u64; 128];
        let mut return_len: u32 = 0;
        let status = host!(
            "ntdll.dll",
            "NtQueryObject": extern "system" fn(HANDLE, i32, *mut c_void, u32, *mut u32) -> i32
        )(
            handle,
            OBJECT_TYPE_INFORMATION,
            buf.as_mut_ptr().cast(),
            size_of_val(&buf) as u32,
            &mut return_len,
        );
        if status < 0 {
            return false;
        }
        // SAFETY: `buf` is 1024 bytes and 8-byte aligned, covering `UnicodeString`.
        let type_name = unsafe { std::ptr::read(buf.as_ptr().cast::<UnicodeString>()) };
        if type_name.length as usize != size_of_val(&EVENT_UTF16) || type_name.buffer.is_null() {
            return false;
        }
        let buf_start = buf.as_ptr() as usize;
        let buf_end = buf_start + size_of_val(&buf);
        let name_start = type_name.buffer as usize;
        let Some(name_end) = name_start.checked_add(size_of_val(&EVENT_UTF16)) else {
            return false;
        };
        if name_start < buf_start || name_end > buf_end {
            return false;
        }
        let mut name = [0u16; 5];
        // SAFETY: verified `type_name.buffer` points to 10 bytes inside `buf`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                type_name.buffer.cast::<u8>(),
                name.as_mut_ptr().cast::<u8>(),
                size_of_val(&EVENT_UTF16),
            );
        }
        name == EVENT_UTF16
    }

    pub(super) fn duplicate_event(raw: *mut c_void) -> Option<OwnedEvent> {
        if raw.is_null() || raw == INVALID_HANDLE_VALUE {
            return None;
        }
        let mut flags: u32 = 0;
        // SAFETY: querying handle flags rejects pseudo-handles and closed/invalid handles.
        if unsafe { GetHandleInformation(raw as HANDLE, &mut flags) } == 0 {
            return None;
        }
        let mut dup: HANDLE = std::ptr::null_mut();
        // SAFETY: duplicating a validated handle within the current process with EVENT_MODIFY_STATE.
        let ok = unsafe {
            let cur = GetCurrentProcess();
            DuplicateHandle(cur, raw as HANDLE, cur, &mut dup, EVENT_MODIFY_STATE, 0, 0)
        };
        if ok == 0 || dup.is_null() {
            return None;
        }
        let owned = OwnedEvent {
            handle: dup,
            #[cfg(test)]
            counter: None,
            #[cfg(test)]
            timestamps: None,
        };
        if !is_event_handle(owned.handle) {
            return None;
        }
        Some(owned)
    }

    pub(super) fn co_task_mem_alloc(size: usize) -> *mut c_void {
        host!("ole32.dll", "CoTaskMemAlloc": extern "system" fn(usize) -> *mut c_void)(size)
    }

    #[cfg(test)]
    pub(super) fn co_task_mem_free(ptr: *mut c_void) {
        host!("ole32.dll", "CoTaskMemFree": extern "system" fn(*mut c_void))(ptr);
    }

    pub(super) fn host_co_create_instance(
        rclsid: *const Guid,
        outer: *mut c_void,
        cls_context: u32,
        riid: *const Guid,
        out: *mut *mut c_void,
    ) -> HRESULT {
        host!(
            "ole32.dll",
            "CoCreateInstance": extern "system" fn(
                *const Guid,
                *mut c_void,
                u32,
                *const Guid,
                *mut *mut c_void,
            ) -> HRESULT
        )(rclsid, outer, cls_context, riid, out)
    }
}

#[cfg(not(windows))]
mod platform {
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, LazyLock, Mutex};
    #[cfg(test)]
    use std::time::Instant;

    static ALLOCATIONS: LazyLock<Mutex<HashMap<usize, Layout>>> = LazyLock::new(Default::default);

    pub(super) struct TimerResolutionGuard;

    impl TimerResolutionGuard {
        pub(super) fn ms1() -> Self {
            Self
        }
    }

    pub(super) struct OwnedEvent {
        counter: Arc<AtomicUsize>,
        #[cfg(test)]
        timestamps: Option<Arc<Mutex<Vec<Instant>>>>,
    }

    impl OwnedEvent {
        #[cfg(test)]
        pub(super) fn for_test(
            counter: Arc<AtomicUsize>,
            timestamps: Option<Arc<Mutex<Vec<Instant>>>>,
        ) -> Self {
            Self {
                counter,
                timestamps,
            }
        }

        pub(super) fn signal(&self) {
            #[cfg(test)]
            if let Some(stamps) = &self.timestamps {
                stamps
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(Instant::now());
            }
            self.counter.fetch_add(1, Ordering::Release);
        }
    }

    pub(super) fn duplicate_event(raw: *mut c_void) -> Option<OwnedEvent> {
        if raw.is_null() || raw == (-1isize) as *mut c_void {
            return None;
        }
        let ptr = raw.cast::<AtomicUsize>();
        // SAFETY: non-Windows unit tests pass `Arc::as_ptr(&counter)` while `counter` is live.
        unsafe {
            Arc::increment_strong_count(ptr);
            Some(OwnedEvent {
                counter: Arc::from_raw(ptr),
                #[cfg(test)]
                timestamps: None,
            })
        }
    }

    pub(super) fn co_task_mem_alloc(size: usize) -> *mut c_void {
        let Ok(layout) = Layout::from_size_align(size.max(1), align_of::<u64>()) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `layout.size() >= 1`.
        let ptr = unsafe { alloc_zeroed(layout) };
        if !ptr.is_null() {
            ALLOCATIONS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(ptr as usize, layout);
        }
        ptr.cast()
    }

    pub(super) fn co_task_mem_free(ptr: *mut c_void) {
        if ptr.is_null() {
            return;
        }
        let layout = ALLOCATIONS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(ptr as usize))
            .expect("co_task_mem_free called on unknown pointer");
        // SAFETY: `ptr` was allocated with `layout` in `co_task_mem_alloc`.
        unsafe { dealloc(ptr.cast(), layout) };
    }
}

#[cfg(windows)]
pub extern "system" fn CoCreateInstance(
    rclsid: *const Guid,
    outer: *mut c_void,
    cls_context: u32,
    riid: *const Guid,
    out: Out,
) -> HRESULT {
    let want_enumerator = !rclsid.is_null()
        && !riid.is_null()
        && !out.is_null()
        && outer.is_null()
        && cls_context & CLSCTX_INPROC_SERVER != 0
        && {
            // SAFETY: checked non-null `rclsid` and `riid`.
            unsafe {
                *rclsid == CLSID_MMDEVICE_ENUMERATOR
                    && (*riid == IID_IMMDEVICE_ENUMERATOR || *riid == IID_IUNKNOWN)
            }
        };

    if !want_enumerator {
        return platform::host_co_create_instance(rclsid, outer, cls_context, riid, out);
    }
    put(out, create_virtual_enumerator())
}

#[cfg(windows)]
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "mmdevapi",
        dlls: &["api-ms-win-core-com-*", "ole32.dll"],
        exports: vec![hle_export!(CoCreateInstance)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn vtbl(obj: *mut c_void) -> *const *const c_void {
        // SAFETY: caller passes a live COM object whose first word is its vtable pointer.
        unsafe { *obj.cast::<*const *const c_void>() }
    }

    unsafe fn call_release(obj: *mut c_void) -> u32 {
        // SAFETY: COM `IUnknown::Release` at slot 2.
        unsafe {
            let f: extern "system" fn(*mut c_void) -> u32 =
                std::mem::transmute(*vtbl(obj).add(2));
            f(obj)
        }
    }

    unsafe fn call_qi(obj: *mut c_void, iid: &Guid, out: *mut *mut c_void) -> HRESULT {
        // SAFETY: COM `IUnknown::QueryInterface` at slot 0.
        unsafe {
            let f: extern "system" fn(*mut c_void, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*vtbl(obj));
            f(obj, iid, out)
        }
    }

    unsafe fn exercise_enumerator(enumerator: *mut c_void, event_raw: *mut c_void, wait_tick: impl Fn()) {
        // SAFETY: exercising our COM objects matching Win64 vtable ABI.
        unsafe {
            let evtbl = vtbl(enumerator);

            let get_by_id: extern "system" fn(*mut c_void, *const u16, Out) -> HRESULT =
                std::mem::transmute(*evtbl.add(5));
            let mut device = std::ptr::null_mut();
            assert_eq!(get_by_id(enumerator, ENDPOINT_ID_UTF16.as_ptr(), &mut device), S_OK);
            assert_eq!(call_release(device), 0);
            assert_eq!(get_by_id(enumerator, [0u16].as_ptr(), &mut device), E_NOTFOUND);
            assert!(device.is_null());

            let mut unknown_enum: *mut c_void = std::ptr::null_mut();
            assert_eq!(call_qi(enumerator, &IID_IMMDEVICE_ENUMERATOR, &mut unknown_enum), S_OK);
            assert_eq!(unknown_enum, enumerator);
            assert_eq!(call_release(unknown_enum), 1);

            let mut bogus: *mut c_void = std::ptr::dangling_mut::<c_void>();
            assert_eq!(call_qi(enumerator, &IID_ISPATIAL_AUDIO_CLIENT, &mut bogus), E_NOINTERFACE);
            assert!(bogus.is_null());

            let reg: extern "system" fn(*mut c_void, *mut c_void) -> HRESULT =
                std::mem::transmute(*evtbl.add(6));
            let unreg: extern "system" fn(*mut c_void, *mut c_void) -> HRESULT =
                std::mem::transmute(*evtbl.add(7));
            assert_eq!(reg(enumerator, std::ptr::null_mut()), E_POINTER);

            let enum_ep: extern "system" fn(*mut c_void, u32, u32, Out) -> HRESULT =
                std::mem::transmute(*evtbl.add(3));
            let mut render_coll: *mut c_void = std::ptr::null_mut();
            assert_eq!(enum_ep(enumerator, E_RENDER, DEVICE_STATE_ACTIVE, &mut render_coll), S_OK);
            assert!(!render_coll.is_null());

            let coll_vtbl = vtbl(render_coll);
            let coll_count: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*coll_vtbl.add(3));
            let coll_item: extern "system" fn(*mut c_void, u32, Out) -> HRESULT =
                std::mem::transmute(*coll_vtbl.add(4));
            let mut count = 0;
            assert_eq!(coll_count(render_coll, &mut count), S_OK);
            assert!(count >= 1);

            let mut item_dev: *mut c_void = std::ptr::null_mut();
            assert_eq!(coll_item(render_coll, 0, &mut item_dev), S_OK);
            assert!(!item_dev.is_null());
            let dev_vtbl = vtbl(item_dev);
            let open_props: extern "system" fn(*mut c_void, u32, Out) -> HRESULT =
                std::mem::transmute(*dev_vtbl.add(4));
            let get_state: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*dev_vtbl.add(6));
            let mut state = 0;
            assert_eq!(get_state(item_dev, &mut state), S_OK);
            assert_eq!(state, DEVICE_STATE_ACTIVE);

            let mut props: *mut c_void = std::ptr::null_mut();
            assert_eq!(open_props(item_dev, 0, &mut props), S_OK);
            let props_vtbl = vtbl(props);
            let get_value: extern "system" fn(*mut c_void, *const PropertyKey, *mut PropVariantUi4) -> HRESULT =
                std::mem::transmute(*props_vtbl.add(5));
            let key = PropertyKey {
                fmtid: PKEY_AUDIO_ENDPOINT_FORM_FACTOR_FMTID,
                pid: 0,
            };
            let mut pv = std::mem::zeroed::<PropVariantUi4>();
            assert_eq!(get_value(props, &key, &mut pv), S_OK);
            assert_eq!(pv.vt, VT_UI4);
            assert_eq!(pv.ul_val, ENDPOINT_FORM_FACTOR_SPEAKERS);
            let get_at: extern "system" fn(*mut c_void, u32, *mut PropertyKey) -> HRESULT =
                std::mem::transmute(*vtbl(props).add(4));
            let mut returned = PropertyKey { fmtid: key.fmtid, pid: u32::MAX };
            assert_eq!(get_at(props, 0, &mut returned), S_OK);
            assert!(returned.fmtid == key.fmtid && returned.pid == 0);
            assert_eq!(get_at(props, 1, &mut returned), E_INVALIDARG);
            returned.pid = 3;
            assert_eq!(get_value(props, &returned, &mut pv), S_OK);
            assert_eq!(pv.vt, 0);
            assert_eq!(call_release(props), 0);
            assert_eq!(call_release(item_dev), 0);
            assert_eq!(call_release(render_coll), 0);

            let get_def: extern "system" fn(*mut c_void, u32, u32, Out) -> HRESULT =
                std::mem::transmute(*evtbl.add(4));
            let mut device: *mut c_void = std::ptr::null_mut();
            assert_eq!(get_def(enumerator, E_RENDER, 0, &mut device), S_OK);
            assert!(!device.is_null());

            let dvtbl = vtbl(device);
            let activate: extern "system" fn(*mut c_void, *const Guid, u32, *const c_void, Out) -> HRESULT =
                std::mem::transmute(*dvtbl.add(3));
            let get_id: extern "system" fn(*mut c_void, *mut *mut u16) -> HRESULT =
                std::mem::transmute(*dvtbl.add(5));

            let mut id_ptr: *mut u16 = std::ptr::null_mut();
            assert_eq!(get_id(device, &mut id_ptr), S_OK);
            assert!(!id_ptr.is_null());
            let mut len = 0;
            while *id_ptr.add(len) != 0 {
                len += 1;
            }
            assert!(len > 0);
            platform::co_task_mem_free(id_ptr.cast());

            let mut audio_client: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                activate(device, &IID_IAUDIO_CLIENT, CLSCTX_INPROC_SERVER, std::ptr::null(), &mut audio_client),
                S_OK
            );
            let ac_vtbl = vtbl(audio_client);
            let get_mix: extern "system" fn(*mut c_void, *mut *mut WaveFormatEx) -> HRESULT =
                std::mem::transmute(*ac_vtbl.add(8));
            let mut mix_fmt: *mut WaveFormatEx = std::ptr::null_mut();
            assert_eq!(get_mix(audio_client, &mut mix_fmt), S_OK);
            assert!(!mix_fmt.is_null());
            let mix_channels = std::ptr::read_unaligned(mix_fmt).nChannels;
            assert!(mix_channels >= 2);
            platform::co_task_mem_free(mix_fmt.cast());
            assert_eq!(call_release(audio_client), 0);

            let mut spatial: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                activate(device, &IID_ISPATIAL_AUDIO_CLIENT, CLSCTX_INPROC_SERVER, std::ptr::null(), &mut spatial),
                S_OK
            );
            let sp_vtbl = vtbl(spatial);
            let get_pos: extern "system" fn(*mut c_void, u32, *mut f32, *mut f32, *mut f32) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(3));
            let get_fmts: extern "system" fn(*mut c_void, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(6));
            let is_supp: extern "system" fn(*mut c_void, *const WaveFormatEx) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(8));
            let act_stream: extern "system" fn(*mut c_void, *const PropVariantBlob, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(10));

            let (mut px, mut py, mut pz) = (0.0f32, 0.0f32, 0.0f32);
            assert_eq!(get_pos(spatial, 2, &mut px, &mut py, &mut pz), S_OK);
            assert!(px * px + py * py + pz * pz > 0.5);

            let mut fmt_enum: *mut c_void = std::ptr::null_mut();
            assert_eq!(get_fmts(spatial, &mut fmt_enum), S_OK);
            let fe_vtbl = vtbl(fmt_enum);
            let fe_count: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*fe_vtbl.add(3));
            let fe_get: extern "system" fn(*mut c_void, u32, *mut *const WaveFormatEx) -> HRESULT =
                std::mem::transmute(*fe_vtbl.add(4));
            let mut nfmts = 0;
            assert_eq!(fe_count(fmt_enum, &mut nfmts), S_OK);
            assert!(nfmts >= 1);
            let mut obj_fmt: *const WaveFormatEx = std::ptr::null();
            assert_eq!(fe_get(fmt_enum, 0, &mut obj_fmt), S_OK);
            assert!(!obj_fmt.is_null());
            assert_eq!(is_supp(spatial, obj_fmt), S_OK);

            let params = SpatialAudioActivationParams {
                object_format: obj_fmt,
                static_object_type_mask: 0x0006,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 0,
                category: 6,
                event_handle: event_raw,
                notify_object: std::ptr::null_mut(),
            };
            let pv_blob = PropVariantBlob {
                vt: VT_BLOB,
                r1: 0,
                r2: 0,
                r3: 0,
                cb_size: size_of::<SpatialAudioActivationParams>() as u32,
                _pad: 0,
                p_blob_data: (&raw const params).cast(),
            };
            let mut stream: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                act_stream(spatial, &pv_blob, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut stream),
                S_OK
            );
            assert!(!stream.is_null());

            let st_vtbl = vtbl(stream);
            let st_start: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(5));
            let st_stop: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(6));
            let st_reset: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(7));
            let st_begin: extern "system" fn(*mut c_void, *mut u32, *mut u32) -> HRESULT =
                std::mem::transmute(*st_vtbl.add(8));
            let st_end: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(9));
            let st_act_obj: extern "system" fn(*mut c_void, u32, Out) -> HRESULT =
                std::mem::transmute(*st_vtbl.add(10));

            assert_eq!(st_start(stream), S_OK);
            wait_tick();

            let (mut dyn_avail, mut frame_count) = (99u32, 0u32);
            assert_eq!(st_begin(stream, &mut dyn_avail, &mut frame_count), S_OK);
            assert_eq!(dyn_avail, 0);
            assert!(frame_count > 0 && frame_count < 768, "frame_count={frame_count}");

            let mut obj_l: *mut c_void = std::ptr::null_mut();
            let mut obj_r: *mut c_void = std::ptr::null_mut();
            assert_eq!(st_act_obj(stream, 2, &mut obj_l), S_OK);
            assert_eq!(st_act_obj(stream, 4, &mut obj_r), S_OK);
            assert_ne!(obj_l, obj_r);

            let obj_vtbl = vtbl(obj_l);
            let obj_get_buf: extern "system" fn(*mut c_void, *mut *mut u8, *mut u32) -> HRESULT =
                std::mem::transmute(*obj_vtbl.add(3));
            let (mut buf_l, mut len_l) = (std::ptr::null_mut(), 0u32);
            let (mut buf_r, mut len_r) = (std::ptr::null_mut(), 0u32);
            assert_eq!(obj_get_buf(obj_l, &mut buf_l, &mut len_l), S_OK);
            assert_eq!(obj_get_buf(obj_r, &mut buf_r, &mut len_r), S_OK);
            assert_ne!(buf_l, buf_r);
            assert_eq!(len_l, frame_count * 4);
            assert_eq!(len_r, frame_count * 4);
            std::slice::from_raw_parts_mut(buf_l, len_l as usize).fill(0x11);
            std::slice::from_raw_parts_mut(buf_r, len_r as usize).fill(0x22);
            assert_eq!(*buf_l, 0x11);
            assert_eq!(*buf_r, 0x22);

            assert_eq!(st_end(stream), S_OK);
            assert_eq!(st_reset(stream), SPTLAUDCLNT_E_STREAM_NOT_STOPPED);
            assert_eq!(st_stop(stream), S_OK);
            assert_eq!(st_reset(stream), S_OK);
            assert_eq!(unreg(enumerator, std::ptr::null_mut()), E_POINTER);

            let _ = call_release(obj_l);
            let _ = call_release(obj_r);
            let _ = call_release(stream);
            let _ = call_release(fmt_enum);
            let _ = call_release(spatial);
            let _ = call_release(device);
            let _ = call_release(enumerator);
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn virtual_spatial_audio_full_lifecycle() {
        use std::sync::atomic::AtomicUsize;

        let ticks = Arc::new(AtomicUsize::new(0));
        let enumerator = create_virtual_enumerator();
        // SAFETY: exercises our COM vtables with an in-memory atomic counter handle.
        unsafe {
            exercise_enumerator(
                enumerator,
                Arc::as_ptr(&ticks).cast_mut().cast(),
                || {
                    let deadline = Instant::now() + Duration::from_secs(1);
                    while ticks.load(Ordering::Acquire) < 4 {
                        assert!(Instant::now() < deadline, "spatial audio pacer did not tick");
                        std::thread::sleep(Duration::from_millis(2));
                    }
                },
            );
        }
        assert!(ticks.load(Ordering::Acquire) >= 4);
    }

    #[cfg(windows)]
    #[test]
    fn virtual_endpoint_works_with_win32_event() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        // SAFETY: creating a host/Wine auto-reset event for testing the virtual COM stack.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());

        let enumerator = create_virtual_enumerator();
        // SAFETY: exercises our virtual COM objects with real Win32 handles and CoTaskMemFree.
        unsafe {
            exercise_enumerator(enumerator, event, || {
                for tick in 0..5 {
                    let wait = WaitForSingleObject(event, 100);
                    assert_eq!(wait, WAIT_OBJECT_0, "virtual spatial pacer timed out at tick {tick}");
                }
            });
            let _ = CloseHandle(event);
        }
    }

    struct TestEvent {
        #[cfg(not(windows))]
        ticks: Arc<std::sync::atomic::AtomicUsize>,
        #[cfg(windows)]
        handle: *mut c_void,
    }

    impl TestEvent {
        fn new() -> Self {
            #[cfg(not(windows))]
            {
                Self {
                    ticks: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                }
            }
            #[cfg(windows)]
            {
                use windows_sys::Win32::System::Threading::CreateEventW;
                // SAFETY: creating a Win32 auto-reset event for tests.
                let handle = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
                assert!(!handle.is_null());
                Self { handle }
            }
        }

        fn raw(&self) -> *mut c_void {
            #[cfg(not(windows))]
            {
                Arc::as_ptr(&self.ticks).cast_mut().cast()
            }
            #[cfg(windows)]
            {
                self.handle
            }
        }
    }

    #[cfg(windows)]
    impl Drop for TestEvent {
        fn drop(&mut self) {
            use windows_sys::Win32::Foundation::CloseHandle;
            // SAFETY: owns the handle created in `TestEvent::new`.
            unsafe {
                let _ = CloseHandle(self.handle);
            }
        }
    }

    fn alloc_odd_offset<T: Copy>(value: T) -> (Vec<u8>, *const T) {
        let mut buf = vec![0xAAu8; size_of::<T>() + 4];
        let offset = if (buf.as_ptr() as usize).is_multiple_of(2) {
            1
        } else {
            0
        };
        // SAFETY: `buf` has at least `size_of::<T>() + 4` bytes and `offset <= 1`.
        let ptr = unsafe { buf.as_mut_ptr().add(offset).cast::<T>() };
        assert_eq!((ptr as usize) % 2, 1);
        // SAFETY: unaligned write of `T` into `buf[offset..offset + size_of::<T>()]`.
        unsafe { std::ptr::write_unaligned(ptr, value) };
        (buf, ptr.cast_const())
    }

    fn make_spatial_client() -> *mut c_void {
        Instance::create(
            Object::new("ISpatialAudioClient", &SPATIAL_CLIENT_VTABLE),
            SpatialAudioClient,
        )
    }

    fn valid_extensible_format() -> WaveFormatExtensible {
        WaveFormatExtensible {
            format: WaveFormatEx {
                wFormatTag: WAVE_FORMAT_EXTENSIBLE,
                nChannels: 1,
                nSamplesPerSec: 48_000,
                nAvgBytesPerSec: 192_000,
                nBlockAlign: 4,
                wBitsPerSample: 32,
                cbSize: 22,
            },
            valid_bits_per_sample: 32,
            channel_mask: 0x0000_0004,
            sub_format: KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
        }
    }

    #[test]
    fn unaligned_packed_structs_and_extensible_format() {
        let ev = TestEvent::new();
        let spatial = make_spatial_client();
        // SAFETY: calls vtable methods on our freshly created `ISpatialAudioClient`.
        unsafe {
            let sp_vtbl = vtbl(spatial);
            let get_max_frames: extern "system" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(7));
            let is_supp: extern "system" fn(*mut c_void, *const WaveFormatEx) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(8));
            let is_avail: extern "system" fn(*mut c_void, *const Guid, *const c_void) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(9));
            let act_stream: extern "system" fn(*mut c_void, *const PropVariantBlob, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(10));

            let (_fmt_buf, odd_fmt) = alloc_odd_offset(STATIC_OBJECT_FORMAT);
            let (_ext_buf, odd_ext) = alloc_odd_offset(valid_extensible_format());
            let (_iid_buf, odd_iid) = alloc_odd_offset(IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM);
            let (_base_iid_buf, odd_base_iid) = alloc_odd_offset(IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM_BASE);

            assert_eq!(is_supp(spatial, odd_fmt), S_OK);
            assert_eq!(is_supp(spatial, odd_ext.cast()), S_OK);

            let mut frames = 0u32;
            assert_eq!(get_max_frames(spatial, odd_fmt, &mut frames), S_OK);
            assert_eq!(frames, SPATIAL_FRAMES);
            frames = 0;
            assert_eq!(get_max_frames(spatial, odd_ext.cast(), &mut frames), S_OK);
            assert_eq!(frames, SPATIAL_FRAMES);

            // Odd-aligned GUID in QueryInterface and IsSpatialAudioStreamAvailable.
            let mut qi_out: *mut c_void = std::ptr::null_mut();
            let (_sp_iid_buf, odd_sp_iid) = alloc_odd_offset(IID_ISPATIAL_AUDIO_CLIENT);
            let qi_fn: extern "system" fn(*mut c_void, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl);
            assert_eq!(qi_fn(spatial, odd_sp_iid, &mut qi_out), S_OK);
            assert_eq!(qi_out, spatial);
            assert_eq!(call_release(qi_out), 1);

            let (_vt_empty_buf, odd_vt_empty) = alloc_odd_offset(0u16);
            let (_vt_ui4_buf, odd_vt_ui4) = alloc_odd_offset(VT_UI4);
            assert_eq!(is_avail(spatial, odd_iid, std::ptr::null()), S_OK);
            assert_eq!(is_avail(spatial, odd_base_iid, odd_vt_empty.cast()), S_OK);
            assert_eq!(is_avail(spatial, odd_iid, odd_vt_ui4.cast()), E_INVALIDARG);

            // Odd-aligned v1 activation params + PropVariantBlob using odd-aligned WaveFormatExtensible.
            let (_p1_buf, odd_p1) = alloc_odd_offset(SpatialAudioActivationParams {
                object_format: odd_ext.cast(),
                static_object_type_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 0,
                category: 6,
                event_handle: ev.raw(),
                notify_object: std::ptr::null_mut(),
            });
            let (_pv1_buf, odd_pv1) = alloc_odd_offset(PropVariantBlob {
                vt: VT_BLOB,
                r1: 0,
                r2: 0,
                r3: 0,
                cb_size: size_of::<SpatialAudioActivationParams>() as u32,
                _pad: 0,
                p_blob_data: odd_p1.cast(),
            });
            let mut stream1: *mut c_void = std::ptr::null_mut();
            assert_eq!(act_stream(spatial, odd_pv1, odd_iid, &mut stream1), S_OK);
            assert!(!stream1.is_null());
            assert_eq!(call_release(stream1), 0);

            // Odd-aligned v2 activation params with options == 0 succeeds, options != 0 fails.
            let (_p2_ok_buf, odd_p2_ok) = alloc_odd_offset(SpatialAudioActivationParams2 {
                object_format: odd_fmt,
                static_object_type_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 0,
                category: 6,
                event_handle: ev.raw(),
                notify_object: std::ptr::null_mut(),
                options: 0,
            });
            let (_pv2_ok_buf, odd_pv2_ok) = alloc_odd_offset(PropVariantBlob {
                vt: VT_BLOB,
                r1: 0,
                r2: 0,
                r3: 0,
                cb_size: size_of::<SpatialAudioActivationParams2>() as u32,
                _pad: 0,
                p_blob_data: odd_p2_ok.cast(),
            });
            let mut stream2: *mut c_void = std::ptr::null_mut();
            assert_eq!(act_stream(spatial, odd_pv2_ok, odd_base_iid, &mut stream2), S_OK);
            assert!(!stream2.is_null());
            assert_eq!(call_release(stream2), 0);

            let (_p2_bad_buf, odd_p2_bad) = alloc_odd_offset(SpatialAudioActivationParams2 {
                object_format: odd_fmt,
                static_object_type_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 0,
                category: 6,
                event_handle: ev.raw(),
                notify_object: std::ptr::null_mut(),
                options: 1,
            });
            let (_pv2_bad_buf, odd_pv2_bad) = alloc_odd_offset(PropVariantBlob {
                vt: VT_BLOB,
                r1: 0,
                r2: 0,
                r3: 0,
                cb_size: size_of::<SpatialAudioActivationParams2>() as u32,
                _pad: 0,
                p_blob_data: odd_p2_bad.cast(),
            });
            let mut stream_bad: *mut c_void = std::ptr::dangling_mut::<c_void>();
            assert_eq!(act_stream(spatial, odd_pv2_bad, odd_iid, &mut stream_bad), E_INVALIDARG);
            assert!(stream_bad.is_null());

            assert_eq!(call_release(spatial), 0);
        }
    }

    #[test]
    fn format_mask_and_activation_validation() {
        let ev = TestEvent::new();
        let spatial = make_spatial_client();
        // SAFETY: calls vtable methods on our `ISpatialAudioClient` and `IAudioFormatEnumerator`.
        unsafe {
            let sp_vtbl = vtbl(spatial);
            let get_pos: extern "system" fn(*mut c_void, u32, *mut f32, *mut f32, *mut f32) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(3));
            let get_mask: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(4));
            let get_max_dyn: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(5));
            let get_fmts: extern "system" fn(*mut c_void, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(6));
            let get_max_frames: extern "system" fn(*mut c_void, *const WaveFormatEx, *mut u32) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(7));
            let is_supp: extern "system" fn(*mut c_void, *const WaveFormatEx) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(8));
            let is_avail: extern "system" fn(*mut c_void, *const Guid, *const c_void) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(9));
            let act_stream: extern "system" fn(*mut c_void, *const PropVariantBlob, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(10));

            // Null pointer checks (including GetSupportedAudioObjectFormatEnumerator with no leak).
            let (mut x, mut y, mut z) = (0.0f32, 0.0f32, 0.0f32);
            assert_eq!(get_pos(spatial, AUDIO_OBJECT_TYPE_FRONT_LEFT, std::ptr::null_mut(), &mut y, &mut z), E_POINTER);
            assert_eq!(get_pos(spatial, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut x, std::ptr::null_mut(), &mut z), E_POINTER);
            assert_eq!(get_pos(spatial, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut x, &mut y, std::ptr::null_mut()), E_POINTER);
            assert_eq!(get_mask(spatial, std::ptr::null_mut()), E_POINTER);
            assert_eq!(get_max_dyn(spatial, std::ptr::null_mut()), E_POINTER);
            assert_eq!(get_fmts(spatial, std::ptr::null_mut()), E_POINTER);
            assert_eq!(is_supp(spatial, std::ptr::null()), E_POINTER);
            assert_eq!(get_max_frames(spatial, &raw const STATIC_OBJECT_FORMAT, std::ptr::null_mut()), E_POINTER);
            let mut frames = 777u32;
            assert_eq!(get_max_frames(spatial, std::ptr::null(), &mut frames), E_POINTER);
            assert_eq!(frames, 0);
            assert_eq!(is_avail(spatial, std::ptr::null(), std::ptr::null()), E_POINTER);

            // Static object positions: reject none, dynamic, multi-bit, unknown; accept all 17 static bits.
            for bad in [
                AUDIO_OBJECT_TYPE_NONE,
                AUDIO_OBJECT_TYPE_DYNAMIC,
                AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT,
                0x0004_0000,
                u32::MAX,
            ] {
                assert_eq!(get_pos(spatial, bad, &mut x, &mut y, &mut z), E_INVALIDARG);
            }
            for bit in 1..=17u32 {
                let kind = 1u32 << bit;
                assert_eq!(get_pos(spatial, kind, &mut x, &mut y, &mut z), S_OK);
                assert!(x.is_finite() && y.is_finite() && z.is_finite());
                assert!(x * x + y * y + z * z > 0.5);
            }

            // FormatEnumerator null & out-of-range checks.
            let mut fmt_enum: *mut c_void = std::ptr::null_mut();
            assert_eq!(get_fmts(spatial, &mut fmt_enum), S_OK);
            let fe_vtbl = vtbl(fmt_enum);
            let fe_count: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*fe_vtbl.add(3));
            let fe_get: extern "system" fn(*mut c_void, u32, *mut *const WaveFormatEx) -> HRESULT =
                std::mem::transmute(*fe_vtbl.add(4));
            assert_eq!(fe_count(fmt_enum, std::ptr::null_mut()), E_POINTER);
            assert_eq!(fe_get(fmt_enum, 0, std::ptr::null_mut()), E_POINTER);
            let mut out_fmt: *const WaveFormatEx = &raw const STATIC_OBJECT_FORMAT;
            assert_eq!(fe_get(fmt_enum, 1, &mut out_fmt), E_INVALIDARG);
            assert!(out_fmt.is_null());
            assert_eq!(call_release(fmt_enum), 0);

            // Unsupported WaveFormatEx variants.
            let bad_formats = [
                WaveFormatEx { wFormatTag: 1, ..STATIC_OBJECT_FORMAT }, // PCM
                WaveFormatEx { nChannels: 2, nAvgBytesPerSec: 384_000, nBlockAlign: 8, ..STATIC_OBJECT_FORMAT },
                WaveFormatEx { nSamplesPerSec: 44_100, nAvgBytesPerSec: 176_400, ..STATIC_OBJECT_FORMAT },
                WaveFormatEx { nAvgBytesPerSec: 96_000, ..STATIC_OBJECT_FORMAT },
                WaveFormatEx { nBlockAlign: 2, ..STATIC_OBJECT_FORMAT },
                WaveFormatEx { wBitsPerSample: 16, ..STATIC_OBJECT_FORMAT },
                WaveFormatEx { cbSize: 2, ..STATIC_OBJECT_FORMAT },
                WaveFormatEx { wFormatTag: WAVE_FORMAT_EXTENSIBLE, cbSize: 0, ..STATIC_OBJECT_FORMAT },
            ];
            for bad in bad_formats {
                assert_eq!(is_supp(spatial, &raw const bad), AUDCLNT_E_UNSUPPORTED_FORMAT);
                frames = 999;
                assert_eq!(get_max_frames(spatial, &raw const bad, &mut frames), AUDCLNT_E_UNSUPPORTED_FORMAT);
                assert_eq!(frames, 0);
            }

            // Unsupported WaveFormatExtensible variants.
            let mut bad_ext_bits = valid_extensible_format();
            bad_ext_bits.valid_bits_per_sample = 24;
            assert_eq!(is_supp(spatial, (&raw const bad_ext_bits).cast()), AUDCLNT_E_UNSUPPORTED_FORMAT);

            let mut bad_ext_sub = valid_extensible_format();
            bad_ext_sub.sub_format = Guid::new(
                0x0000_0001,
                0x0000,
                0x0010,
                [0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71],
            );
            assert_eq!(is_supp(spatial, (&raw const bad_ext_sub).cast()), AUDCLNT_E_UNSUPPORTED_FORMAT);

            let mut bad_ext_cb = valid_extensible_format();
            bad_ext_cb.format.cbSize = 20;
            assert_eq!(is_supp(spatial, (&raw const bad_ext_cb).cast()), AUDCLNT_E_UNSUPPORTED_FORMAT);

            // IsSpatialAudioStreamAvailable rejects unrelated stream UUIDs.
            assert_eq!(
                is_avail(spatial, &IID_IAUDIO_CLIENT, std::ptr::null()),
                SPTLAUDCLNT_E_STREAM_NOT_AVAILABLE
            );

            // ActivateSpatialAudioStream validation matrix.
            let base_params = SpatialAudioActivationParams {
                object_format: &raw const STATIC_OBJECT_FORMAT,
                static_object_type_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 0,
                category: 6,
                event_handle: ev.raw(),
                notify_object: std::ptr::null_mut(),
            };
            let make_pv = |p: &SpatialAudioActivationParams| PropVariantBlob {
                vt: VT_BLOB,
                r1: 0,
                r2: 0,
                r3: 0,
                cb_size: size_of::<SpatialAudioActivationParams>() as u32,
                _pad: 0,
                p_blob_data: (p as *const SpatialAudioActivationParams).cast(),
            };

            let pv_ok = make_pv(&base_params);
            let mut out: *mut c_void = std::ptr::dangling_mut::<c_void>();
            assert_eq!(act_stream(spatial, std::ptr::null(), &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_POINTER);
            assert!(out.is_null());
            out = std::ptr::dangling_mut::<c_void>();
            assert_eq!(act_stream(spatial, &pv_ok, std::ptr::null(), &mut out), E_POINTER);
            assert!(out.is_null());
            assert_eq!(act_stream(spatial, &pv_ok, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, std::ptr::null_mut()), E_POINTER);

            out = std::ptr::dangling_mut::<c_void>();
            assert_eq!(act_stream(spatial, &pv_ok, &IID_IAUDIO_CLIENT, &mut out), E_NOINTERFACE);
            assert!(out.is_null());

            let pv_bad_vt = PropVariantBlob { vt: VT_UI4, ..pv_ok };
            assert_eq!(act_stream(spatial, &pv_bad_vt, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);
            let pv_null_data = PropVariantBlob { p_blob_data: std::ptr::null(), ..pv_ok };
            assert_eq!(act_stream(spatial, &pv_null_data, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);
            for bad_size in [0u32, 39, 41, 48] {
                let pv_bad_sz = PropVariantBlob { cb_size: bad_size, ..pv_ok };
                assert_eq!(act_stream(spatial, &pv_bad_sz, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);
            }

            let p_null_fmt = SpatialAudioActivationParams { object_format: std::ptr::null(), ..base_params };
            let pv_null_fmt = make_pv(&p_null_fmt);
            assert_eq!(act_stream(spatial, &pv_null_fmt, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);

            let bad_fmt = WaveFormatEx { wFormatTag: 1, ..STATIC_OBJECT_FORMAT };
            let p_bad_fmt = SpatialAudioActivationParams { object_format: &raw const bad_fmt, ..base_params };
            let pv_bad_fmt = make_pv(&p_bad_fmt);
            assert_eq!(act_stream(spatial, &pv_bad_fmt, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), AUDCLNT_E_UNSUPPORTED_FORMAT);

            for bad_mask in [AUDIO_OBJECT_TYPE_DYNAMIC, 0x0004_0000, AUDIO_OBJECT_TYPE_FRONT_LEFT | 0x0008_0000] {
                let p = SpatialAudioActivationParams { static_object_type_mask: bad_mask, ..base_params };
                let pv = make_pv(&p);
                assert_eq!(act_stream(spatial, &pv, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);
            }

            // min > max -> E_INVALIDARG; mask == 0 && max == 0 -> E_INVALIDARG; min > 0 -> NO_MORE_OBJECTS.
            let p_min_gt_max = SpatialAudioActivationParams {
                min_dynamic_object_count: 2,
                max_dynamic_object_count: 1,
                ..base_params
            };
            assert_eq!(act_stream(spatial, &make_pv(&p_min_gt_max), &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);

            let p_empty = SpatialAudioActivationParams {
                static_object_type_mask: 0,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 0,
                ..base_params
            };
            assert_eq!(act_stream(spatial, &make_pv(&p_empty), &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);

            let p_min_dyn = SpatialAudioActivationParams {
                min_dynamic_object_count: 1,
                max_dynamic_object_count: 4,
                ..base_params
            };
            assert_eq!(
                act_stream(spatial, &make_pv(&p_min_dyn), &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out),
                SPTLAUDCLNT_E_NO_MORE_OBJECTS
            );

            // Reject null and INVALID_HANDLE_VALUE event handles.
            let p_null_ev = SpatialAudioActivationParams { event_handle: std::ptr::null_mut(), ..base_params };
            assert_eq!(act_stream(spatial, &make_pv(&p_null_ev), &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);

            let p_invalid_ev = SpatialAudioActivationParams {
                event_handle: (-1isize) as *mut c_void,
                ..base_params
            };
            assert_eq!(act_stream(spatial, &make_pv(&p_invalid_ev), &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut out), E_INVALIDARG);

            assert_eq!(call_release(spatial), 0);
        }
    }

    #[test]
    fn spatial_stream_and_object_state_machine() {
        let ev = TestEvent::new();
        let spatial = make_spatial_client();
        // SAFETY: exercises the full stream and object COM state machine.
        unsafe {
            let sp_vtbl = vtbl(spatial);
            let act_stream: extern "system" fn(*mut c_void, *const PropVariantBlob, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(10));

            let params = SpatialAudioActivationParams {
                object_format: &raw const STATIC_OBJECT_FORMAT,
                static_object_type_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT,
                min_dynamic_object_count: 0,
                max_dynamic_object_count: 0,
                category: 6,
                event_handle: ev.raw(),
                notify_object: std::ptr::null_mut(),
            };
            let pv = PropVariantBlob {
                vt: VT_BLOB,
                r1: 0,
                r2: 0,
                r3: 0,
                cb_size: size_of::<SpatialAudioActivationParams>() as u32,
                _pad: 0,
                p_blob_data: (&raw const params).cast(),
            };
            let mut stream: *mut c_void = std::ptr::null_mut();
            assert_eq!(act_stream(spatial, &pv, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut stream), S_OK);
            assert!(!stream.is_null());

            let st_vtbl = vtbl(stream);
            let st_avail_dyn: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*st_vtbl.add(3));
            let st_service: extern "system" fn(*mut c_void, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*st_vtbl.add(4));
            let st_start: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(5));
            let st_stop: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(6));
            let st_reset: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(7));
            let st_begin: extern "system" fn(*mut c_void, *mut u32, *mut u32) -> HRESULT =
                std::mem::transmute(*st_vtbl.add(8));
            let st_end: extern "system" fn(*mut c_void) -> HRESULT = std::mem::transmute(*st_vtbl.add(9));
            let st_act_obj: extern "system" fn(*mut c_void, u32, Out) -> HRESULT =
                std::mem::transmute(*st_vtbl.add(10));

            // Null checks & GetService.
            assert_eq!(st_avail_dyn(stream, std::ptr::null_mut()), E_POINTER);
            let mut dyn_count = 42u32;
            assert_eq!(st_avail_dyn(stream, &mut dyn_count), S_OK);
            assert_eq!(dyn_count, 0);

            let mut svc: *mut c_void = std::ptr::dangling_mut::<c_void>();
            assert_eq!(st_service(stream, std::ptr::null(), &mut svc), E_POINTER);
            assert!(svc.is_null());
            assert_eq!(st_service(stream, &IID_IUNKNOWN, std::ptr::null_mut()), E_POINTER);
            svc = std::ptr::dangling_mut::<c_void>();
            assert_eq!(st_service(stream, &IID_IUNKNOWN, &mut svc), E_NOINTERFACE);
            assert!(svc.is_null());

            // Pre-Start transitions.
            assert_eq!(st_stop(stream), S_OK);
            assert_eq!(st_reset(stream), S_OK);
            let (mut avail, mut frames) = (0u32, 0u32);
            assert_eq!(st_begin(stream, &mut avail, &mut frames), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(st_end(stream), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, std::ptr::null_mut()), E_POINTER);
            let mut obj_pre: *mut c_void = std::ptr::dangling_mut::<c_void>();
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut obj_pre), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert!(obj_pre.is_null());

            // Start & double-Start.
            assert_eq!(st_start(stream), S_OK);
            assert_eq!(st_start(stream), AUDCLNT_E_NOT_STOPPED);
            assert_eq!(st_reset(stream), SPTLAUDCLNT_E_STREAM_NOT_STOPPED);
            assert_eq!(st_end(stream), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut obj_pre), SPTLAUDCLNT_E_OUT_OF_ORDER);

            // BeginUpdating null checks & nesting.
            assert_eq!(st_begin(stream, std::ptr::null_mut(), &mut frames), E_POINTER);
            assert_eq!(st_begin(stream, &mut avail, std::ptr::null_mut()), E_POINTER);
            assert_eq!(st_begin(stream, &mut avail, &mut frames), S_OK);
            assert_eq!(avail, 0);
            assert_eq!(frames, SPATIAL_FRAMES);
            assert_eq!(st_begin(stream, &mut avail, &mut frames), SPTLAUDCLNT_E_OUT_OF_ORDER);

            // ActivateSpatialAudioObject validation during update.
            let mut tmp_obj: *mut c_void = std::ptr::dangling_mut::<c_void>();
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_NONE, &mut tmp_obj), E_INVALIDARG);
            assert!(tmp_obj.is_null());
            assert_eq!(
                st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT, &mut tmp_obj),
                E_INVALIDARG
            );
            assert_eq!(st_act_obj(stream, 0x0004_0000, &mut tmp_obj), E_INVALIDARG);
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_DYNAMIC, &mut tmp_obj), SPTLAUDCLNT_E_NO_MORE_OBJECTS);
            assert_eq!(
                st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_CENTER, &mut tmp_obj),
                SPTLAUDCLNT_E_STATIC_OBJECT_NOT_AVAILABLE
            );

            let mut obj_l: *mut c_void = std::ptr::null_mut();
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut obj_l), S_OK);
            assert!(!obj_l.is_null());
            assert_eq!(
                st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut tmp_obj),
                SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE
            );

            let obj_vtbl = vtbl(obj_l);
            let obj_get_buf: extern "system" fn(*mut c_void, *mut *mut u8, *mut u32) -> HRESULT =
                std::mem::transmute(*obj_vtbl.add(3));
            let obj_eos: extern "system" fn(*mut c_void, u32) -> HRESULT =
                std::mem::transmute(*obj_vtbl.add(4));
            let obj_is_active: extern "system" fn(*mut c_void, *mut i32) -> HRESULT =
                std::mem::transmute(*obj_vtbl.add(5));
            let obj_get_type: extern "system" fn(*mut c_void, *mut u32) -> HRESULT =
                std::mem::transmute(*obj_vtbl.add(6));
            let obj_set_pos: extern "system" fn(*mut c_void, f32, f32, f32) -> HRESULT =
                std::mem::transmute(*obj_vtbl.add(7));
            let obj_set_vol: extern "system" fn(*mut c_void, f32) -> HRESULT =
                std::mem::transmute(*obj_vtbl.add(8));

            // Object getters & null checks.
            assert_eq!(obj_is_active(obj_l, std::ptr::null_mut()), E_POINTER);
            assert_eq!(obj_get_type(obj_l, std::ptr::null_mut()), E_POINTER);
            let (mut active, mut kind) = (0i32, 0u32);
            assert_eq!(obj_is_active(obj_l, &mut active), S_OK);
            assert_eq!(active, 1);
            assert_eq!(obj_get_type(obj_l, &mut kind), S_OK);
            assert_eq!(kind, AUDIO_OBJECT_TYPE_FRONT_LEFT);

            let (mut buf, mut len) = (std::ptr::dangling_mut::<u8>(), 99u32);
            assert_eq!(obj_get_buf(obj_l, std::ptr::null_mut(), &mut len), E_POINTER);
            assert_eq!(len, 0);
            assert_eq!(obj_get_buf(obj_l, &mut buf, std::ptr::null_mut()), E_POINTER);
            assert!(buf.is_null());
            assert_eq!(obj_get_buf(obj_l, &mut buf, &mut len), S_OK);
            assert!(!buf.is_null());
            assert_eq!(len, SPATIAL_FRAMES * 4);

            // SetPosition & SetVolume validation.
            assert_eq!(obj_set_pos(obj_l, f32::NAN, 0.0, 0.0), E_INVALIDARG);
            assert_eq!(obj_set_pos(obj_l, 0.0, f32::INFINITY, 0.0), E_INVALIDARG);
            assert_eq!(obj_set_pos(obj_l, 0.0, 0.0, f32::NEG_INFINITY), E_INVALIDARG);
            assert_eq!(obj_set_pos(obj_l, 1.0, 0.0, 0.0), SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED);

            assert_eq!(obj_set_vol(obj_l, f32::NAN), E_INVALIDARG);
            assert_eq!(obj_set_vol(obj_l, -0.01), E_INVALIDARG);
            assert_eq!(obj_set_vol(obj_l, 1.01), E_INVALIDARG);
            assert_eq!(obj_set_vol(obj_l, f32::INFINITY), E_INVALIDARG);
            assert_eq!(obj_set_vol(obj_l, 0.0), S_OK);
            assert_eq!(obj_set_vol(obj_l, 0.5), S_OK);
            assert_eq!(obj_set_vol(obj_l, 1.0), S_OK);

            // SetEndOfStream invalid frame count must NOT deactivate.
            assert_eq!(obj_eos(obj_l, SPATIAL_FRAMES + 1), E_INVALIDARG);
            assert_eq!(obj_is_active(obj_l, &mut active), S_OK);
            assert_eq!(active, 1);

            // SetEndOfStream valid deactivates and frees static channel slot.
            assert_eq!(obj_eos(obj_l, SPATIAL_FRAMES), S_OK);
            assert_eq!(obj_is_active(obj_l, &mut active), S_OK);
            assert_eq!(active, 0);
            assert_eq!(obj_get_buf(obj_l, &mut buf, &mut len), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert!(buf.is_null() && len == 0);
            assert_eq!(obj_set_vol(obj_l, 0.5), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(obj_set_pos(obj_l, 0.0, 0.0, -1.0), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(obj_eos(obj_l, 0), SPTLAUDCLNT_E_OUT_OF_ORDER);

            // Reactivate FrontLeft, then drop the old deactivated object: new one stays active.
            let mut obj_l2: *mut c_void = std::ptr::null_mut();
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut obj_l2), S_OK);
            assert_eq!(call_release(obj_l), 0);
            assert_eq!(
                st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut tmp_obj),
                SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE
            );

            // Dropping an active object clears its static bit.
            let mut obj_r: *mut c_void = std::ptr::null_mut();
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_RIGHT, &mut obj_r), S_OK);
            assert_eq!(call_release(obj_r), 0);
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_RIGHT, &mut obj_r), S_OK);

            // EndUpdating: active objects stay IsActive == 1, but mutators/GetBuffer return OUT_OF_ORDER.
            assert_eq!(st_end(stream), S_OK);
            assert_eq!(st_end(stream), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert_eq!(obj_is_active(obj_l2, &mut active), S_OK);
            assert_eq!(active, 1);
            buf = std::ptr::dangling_mut::<u8>();
            len = 5;
            assert_eq!(obj_get_buf(obj_l2, &mut buf, &mut len), SPTLAUDCLNT_E_OUT_OF_ORDER);
            assert!(buf.is_null() && len == 0);
            assert_eq!(obj_set_vol(obj_l2, 0.5), SPTLAUDCLNT_E_OUT_OF_ORDER);

            // Stop pauses active objects (IsActive == 0); Start resumes them without Reset.
            assert_eq!(st_stop(stream), S_OK);
            assert_eq!(obj_is_active(obj_l2, &mut active), S_OK);
            assert_eq!(active, 0);
            assert_eq!(st_start(stream), S_OK);
            assert_eq!(obj_is_active(obj_l2, &mut active), S_OK);
            assert_eq!(active, 1);
            assert_eq!(st_begin(stream, &mut avail, &mut frames), S_OK);
            assert_eq!(obj_get_buf(obj_l2, &mut buf, &mut len), S_OK);
            assert!(!buf.is_null() && len == SPATIAL_FRAMES * 4);
            assert_eq!(st_end(stream), S_OK);

            // Stop + Reset increments generation and invalidates old objects.
            assert_eq!(st_stop(stream), S_OK);
            assert_eq!(obj_is_active(obj_l2, &mut active), S_OK);
            assert_eq!(active, 0);
            assert_eq!(st_reset(stream), S_OK);

            assert_eq!(st_start(stream), S_OK);
            assert_eq!(st_begin(stream, &mut avail, &mut frames), S_OK);
            assert_eq!(obj_is_active(obj_l2, &mut active), S_OK);
            assert_eq!(active, 0);
            buf = std::ptr::dangling_mut::<u8>();
            len = 5;
            assert_eq!(obj_get_buf(obj_l2, &mut buf, &mut len), SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
            assert!(buf.is_null() && len == 0);
            assert_eq!(obj_set_vol(obj_l2, 0.5), SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
            assert_eq!(obj_set_pos(obj_l2, 0.0, 0.0, -1.0), SPTLAUDCLNT_E_RESOURCES_INVALIDATED);
            assert_eq!(obj_eos(obj_l2, 0), SPTLAUDCLNT_E_RESOURCES_INVALIDATED);

            // Fresh FrontLeft activation succeeds after Reset; dropping old object does not disturb it.
            let mut obj_l3: *mut c_void = std::ptr::null_mut();
            assert_eq!(st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut obj_l3), S_OK);
            assert_eq!(call_release(obj_l2), 0);
            assert_eq!(call_release(obj_r), 0);
            assert_eq!(
                st_act_obj(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut tmp_obj),
                SPTLAUDCLNT_E_OBJECT_ALREADY_ACTIVE
            );

            // Dropping stream before object marks object destroyed cleanly.
            assert_eq!(call_release(stream), 0);
            assert_eq!(obj_is_active(obj_l3, &mut active), S_OK);
            assert_eq!(active, 0);
            buf = std::ptr::dangling_mut::<u8>();
            len = 5;
            assert_eq!(obj_get_buf(obj_l3, &mut buf, &mut len), SPTLAUDCLNT_E_DESTROYED);
            assert!(buf.is_null() && len == 0);
            assert_eq!(obj_set_vol(obj_l3, 0.5), SPTLAUDCLNT_E_DESTROYED);
            assert_eq!(obj_set_pos(obj_l3, 0.0, 0.0, -1.0), SPTLAUDCLNT_E_DESTROYED);
            assert_eq!(obj_eos(obj_l3, 0), SPTLAUDCLNT_E_DESTROYED);
            assert_eq!(obj_get_type(obj_l3, &mut kind), S_OK);
            assert_eq!(kind, AUDIO_OBJECT_TYPE_FRONT_LEFT);
            assert_eq!(call_release(obj_l3), 0);

            assert_eq!(call_release(spatial), 0);
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_event_handle_validation() {
        use windows_sys::Win32::Foundation::{
            CloseHandle, INVALID_HANDLE_VALUE, WAIT_OBJECT_0, WAIT_TIMEOUT,
        };
        use windows_sys::Win32::System::Threading::{
            CreateEventW, CreateMutexW, GetCurrentProcess, GetCurrentThread, WaitForSingleObject,
        };

        let spatial = make_spatial_client();
        // SAFETY: exercises Win32 handle validation against real kernel handles.
        unsafe {
            let sp_vtbl = vtbl(spatial);
            let act_stream: extern "system" fn(*mut c_void, *const PropVariantBlob, *const Guid, Out) -> HRESULT =
                std::mem::transmute(*sp_vtbl.add(10));

            let try_activate = |handle: *mut c_void| -> (HRESULT, *mut c_void) {
                let params = SpatialAudioActivationParams {
                    object_format: &raw const STATIC_OBJECT_FORMAT,
                    static_object_type_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT,
                    min_dynamic_object_count: 0,
                    max_dynamic_object_count: 0,
                    category: 6,
                    event_handle: handle,
                    notify_object: std::ptr::null_mut(),
                };
                let pv = PropVariantBlob {
                    vt: VT_BLOB,
                    r1: 0,
                    r2: 0,
                    r3: 0,
                    cb_size: size_of::<SpatialAudioActivationParams>() as u32,
                    _pad: 0,
                    p_blob_data: (&raw const params).cast(),
                };
                let mut stream: *mut c_void = std::ptr::null_mut();
                let hr = act_stream(spatial, &pv, &IID_ISPATIAL_AUDIO_OBJECT_RENDER_STREAM, &mut stream);
                (hr, stream)
            };

            // Null, INVALID_HANDLE_VALUE, and pseudo-handles (-1, -2) must fail.
            for bad in [
                std::ptr::null_mut(),
                INVALID_HANDLE_VALUE,
                GetCurrentProcess(),
                GetCurrentThread(),
            ] {
                assert!(platform::duplicate_event(bad).is_none());
                let (hr, stream) = try_activate(bad);
                assert_eq!(hr, E_INVALIDARG);
                assert!(stream.is_null());
            }

            // Closed event handle must fail.
            let closed = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            assert!(!closed.is_null());
            assert_ne!(CloseHandle(closed), 0);
            assert!(platform::duplicate_event(closed).is_none());
            let (hr, stream) = try_activate(closed);
            assert_eq!(hr, E_INVALIDARG);
            assert!(stream.is_null());

            // Non-event kernel handle (Mutex) must be rejected by NtQueryObject type check.
            let mutex = CreateMutexW(std::ptr::null(), 0, std::ptr::null());
            assert!(!mutex.is_null());
            assert!(platform::duplicate_event(mutex).is_none());
            let (hr, stream) = try_activate(mutex);
            assert_eq!(hr, E_INVALIDARG);
            assert!(stream.is_null());
            let _ = CloseHandle(mutex);

            // Real event handle must succeed WITHOUT being signaled during validation.
            let event = CreateEventW(std::ptr::null(), 0, 0, std::ptr::null());
            assert!(!event.is_null());
            let (hr, stream) = try_activate(event);
            assert_eq!(hr, S_OK);
            assert!(!stream.is_null());
            assert_eq!(WaitForSingleObject(event, 0), WAIT_TIMEOUT);
            assert_eq!(call_release(stream), 0);
            let _ = CloseHandle(event);

            // Pre-signaled event must remain signaled (validation never consumes/resets state).
            let pre_signaled = CreateEventW(std::ptr::null(), 0, 1, std::ptr::null());
            assert!(!pre_signaled.is_null());
            let (hr, stream_sig) = try_activate(pre_signaled);
            assert_eq!(hr, S_OK);
            assert!(!stream_sig.is_null());
            assert_eq!(WaitForSingleObject(pre_signaled, 0), WAIT_OBJECT_0);
            assert_eq!(call_release(stream_sig), 0);
            let _ = CloseHandle(pre_signaled);

            assert_eq!(call_release(spatial), 0);
        }
    }

    fn create_test_stream(event: platform::OwnedEvent) -> *mut Instance<RenderStream> {
        Instance::create(
            Object::new("ISpatialAudioObjectRenderStream", &STREAM_VTABLE),
            RenderStream {
                event: Arc::new(event),
                pacer: Mutex::new(None),
                shared: Arc::new(StreamShared {
                    bytes_per_frame: size_of::<f32>(),
                    allowed_static_mask: AUDIO_OBJECT_TYPE_FRONT_LEFT | AUDIO_OBJECT_TYPE_FRONT_RIGHT,
                    state: Mutex::new(StreamState::default()),
                }),
                active_workers: Arc::new(AtomicUsize::new(0)),
                peak_workers: Arc::new(AtomicUsize::new(0)),
            },
        )
        .cast()
    }

    #[test]
    fn raw_audio_buffer_repeated_get_buffer_has_stable_pointer_and_aliasing_safety() {
        assert!(RawAudioBuffer::alloc_zeroed(0).is_none());

        let ticks = Arc::new(AtomicUsize::new(0));
        let stream = create_test_stream(platform::OwnedEvent::for_test(ticks, None));
        assert_eq!(
            stream_activate_object(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(stream_start(stream), S_OK);
        let (mut avail, mut frames) = (0u32, 0u32);
        assert_eq!(stream_begin_updating(stream, &mut avail, &mut frames), S_OK);

        let mut obj: *mut c_void = std::ptr::null_mut();
        assert_eq!(stream_activate_object(stream, AUDIO_OBJECT_TYPE_FRONT_LEFT, &mut obj), S_OK);
        assert!(!obj.is_null());

        let typed = obj.cast::<Instance<SpatialAudioObject>>();
        let mut dummy_ptr: *mut u8 = std::ptr::null_mut();
        let mut dummy_len: u32 = 0;
        assert_eq!(
            object_get_buffer(typed, std::ptr::null_mut(), &mut dummy_len),
            E_POINTER
        );
        assert_eq!(
            object_get_buffer(typed, &mut dummy_ptr, std::ptr::null_mut()),
            E_POINTER
        );

        let (mut ptr1, mut len1) = (std::ptr::null_mut(), 0u32);
        let (mut ptr2, mut len2) = (std::ptr::null_mut(), 0u32);
        assert_eq!(object_get_buffer(typed, &mut ptr1, &mut len1), S_OK);
        assert_eq!(object_get_buffer(typed, &mut ptr2, &mut len2), S_OK);

        let expected_len = (SPATIAL_FRAMES as usize) * size_of::<f32>();
        assert!(!ptr1.is_null());
        assert_eq!(ptr1, ptr2);
        assert_eq!(len1 as usize, expected_len);
        assert_eq!(len2, len1);
        assert_eq!((ptr1 as usize) % RawAudioBuffer::ALIGN, 0);

        let half = expected_len / 2;
        // SAFETY: `ptr1` and `ptr2` point to the same 16-byte-aligned `RawAudioBuffer`
        // allocation of `expected_len` bytes, which stays live until `call_release(obj)`.
        unsafe {
            for offset in 0..expected_len {
                assert_eq!(*ptr1.add(offset), 0, "buffer not zeroed at byte {offset}");
            }
            std::ptr::write_bytes(ptr1, 0xA5, half);
            std::ptr::write_bytes(ptr2.add(half), 0x5A, expected_len - half);
            for offset in 0..half {
                assert_eq!(*ptr2.add(offset), 0xA5);
            }
            for offset in half..expected_len {
                assert_eq!(*ptr1.add(offset), 0x5A);
            }
            assert_eq!(stream_end_updating(stream), S_OK);
            assert_eq!(stream_stop(stream), S_OK);
            assert_eq!(call_release(obj), 0);
            assert_eq!(call_release(stream.cast()), 0);
        }
    }

    #[test]
    fn pacer_rational_offsets_and_anti_burst_recovery() {
        assert_eq!(spatial_tick_offset(0), Duration::ZERO);
        assert_eq!(spatial_tick_offset(1), Duration::from_nanos(5_333_333));
        assert_eq!(spatial_tick_offset(3), Duration::from_millis(16));
        assert_eq!(spatial_tick_offset(1875), Duration::from_secs(10));

        let origin = Instant::now();
        let tick1 = origin + spatial_tick_offset(1);

        // Small scheduler jitter (+2 ms) preserves origin so drift never accumulates.
        let now_jitter = tick1 + Duration::from_millis(2);
        let (o, t, d) = next_pacer_deadline(origin, 1, now_jitter);
        assert_eq!(o, origin);
        assert_eq!(t, 2);
        assert_eq!(d, origin + spatial_tick_offset(2));
        assert!(d.duration_since(now_jitter) >= MIN_PACER_GAP);

        // Sub-millisecond gap before the next tick re-anchors instead of firing a burst.
        let now_too_close = origin + spatial_tick_offset(2) - Duration::from_micros(500);
        let (o, t, d) = next_pacer_deadline(origin, 1, now_too_close);
        assert_eq!(o, now_too_close);
        assert_eq!(t, 1);
        assert_eq!(d, now_too_close + spatial_tick_offset(1));

        // 15 ms and 50 ms stalls re-anchor cleanly without zero-sleep catch-up bursts.
        for stall_ms in [15u64, 50] {
            let now_stall = tick1 + Duration::from_millis(stall_ms);
            let (o, t, d) = next_pacer_deadline(origin, 1, now_stall);
            assert_eq!(o, now_stall);
            assert_eq!(t, 1);
            assert_eq!(d, now_stall + spatial_tick_offset(1));
        }
    }

    #[test]
    fn pacer_ignores_spurious_condvar_wakeups() {
        let ticks = Arc::new(AtomicUsize::new(0));
        let event = platform::OwnedEvent::for_test(Arc::clone(&ticks), None);
        let stream = create_test_stream(event);

        assert_eq!(stream_start(stream), S_OK);
        let deadline = Instant::now() + Duration::from_secs(1);
        while ticks.load(Ordering::Acquire) < 1 {
            assert!(Instant::now() < deadline, "pacer missed initial tick");
            std::thread::yield_now();
        }
        // Wait for a fresh tick transition so we start right at the beginning of a period.
        let initial = ticks.load(Ordering::Acquire);
        while ticks.load(Ordering::Acquire) == initial {
            assert!(Instant::now() < deadline, "pacer missed second tick");
            std::thread::yield_now();
        }

        // SAFETY: `stream` is live until `call_release` below.
        let stop = {
            let guard = unsafe { &*stream }
                .state()
                .pacer
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            Arc::clone(&guard.as_ref().expect("pacer running").stop)
        };

        let baseline = ticks.load(Ordering::Acquire);
        let start = Instant::now();
        for _ in 0..50 {
            stop.1.notify_all();
        }
        let burst_elapsed = start.elapsed();
        let after_burst = ticks.load(Ordering::Acquire);
        if burst_elapsed < Duration::from_millis(3) {
            assert_eq!(
                after_burst, baseline,
                "spurious notify_all triggered early tick in {burst_elapsed:?}"
            );
        }

        // Keep hammering spurious wakeups over ~20 ms while `*stopped == false`.
        for _ in 0..10 {
            for _ in 0..20 {
                stop.1.notify_all();
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let total_elapsed = start.elapsed();
        let added = ticks.load(Ordering::Acquire) - baseline;
        let max_expected = (total_elapsed.as_nanos() / 5_000_000) as usize + 3;

        assert_eq!(stream_stop(stream), S_OK);
        // SAFETY: releasing our test-created stream.
        assert_eq!(unsafe { call_release(stream.cast()) }, 0);

        assert!(added >= 1, "pacer stopped advancing under spurious wakeups");
        assert!(
            added <= max_expected,
            "spurious wakeups caused burst signals: added={added} in {total_elapsed:?} (max_expected={max_expected})"
        );
    }

    #[test]
    fn pacer_concurrent_start_stop_never_overlaps_workers() {
        let ticks = Arc::new(AtomicUsize::new(0));
        let event = platform::OwnedEvent::for_test(Arc::clone(&ticks), None);
        let stream = create_test_stream(event);

        // Confirm at least one tick runs before hammering concurrent Start/Stop.
        assert_eq!(stream_start(stream), S_OK);
        let deadline = Instant::now() + Duration::from_secs(1);
        while ticks.load(Ordering::Acquire) < 1 {
            assert!(Instant::now() < deadline, "pacer failed initial tick");
            std::thread::yield_now();
        }

        let stream_addr = stream as usize;
        std::thread::scope(|scope| {
            for worker_id in 0..6usize {
                scope.spawn(move || {
                    let ptr = stream_addr as *mut Instance<RenderStream>;
                    for iter in 0..35usize {
                        if (worker_id + iter) % 2 == 0 {
                            let hr = stream_start(ptr);
                            assert!(
                                matches!(hr, S_OK | AUDCLNT_E_NOT_STOPPED),
                                "unexpected stream_start HRESULT: {hr:#x}"
                            );
                        } else {
                            assert_eq!(stream_stop(ptr), S_OK);
                        }
                        if iter % 5 == 0 {
                            std::thread::sleep(Duration::from_micros(200));
                        } else {
                            std::thread::yield_now();
                        }
                    }
                });
            }
        });

        assert_eq!(stream_stop(stream), S_OK);
        // SAFETY: `stream` is still owned by this test until `call_release`.
        let (active, peak) = {
            let state = unsafe { &*stream }.state();
            (
                state.active_workers.load(Ordering::Acquire),
                state.peak_workers.load(Ordering::Acquire),
            )
        };
        assert_eq!(active, 0, "worker still active after stream_stop");
        assert!(peak <= 1, "overlapping pacer workers observed: peak={peak}");

        let ticks_after_stop = ticks.load(Ordering::Acquire);
        assert!(ticks_after_stop >= 1);
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(
            ticks.load(Ordering::Acquire),
            ticks_after_stop,
            "event incremented after stream_stop completed"
        );

        // SAFETY: releasing our test-created stream.
        assert_eq!(unsafe { call_release(stream.cast()) }, 0);
    }

    #[test]
    fn pacer_cadence_has_no_burst_ticks_and_accurate_average() {
        let ticks = Arc::new(AtomicUsize::new(0));
        let stamps = Arc::new(Mutex::new(Vec::with_capacity(32)));
        let event = platform::OwnedEvent::for_test(
            Arc::clone(&ticks),
            Some(Arc::clone(&stamps)),
        );
        let stream = create_test_stream(event);

        assert_eq!(stream_start(stream), S_OK);
        let deadline = Instant::now() + Duration::from_secs(2);
        while ticks.load(Ordering::Acquire) < 20 {
            assert!(Instant::now() < deadline, "timed out waiting for 20 pacer ticks");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(stream_stop(stream), S_OK);
        // SAFETY: releasing our test-created stream.
        assert_eq!(unsafe { call_release(stream.cast()) }, 0);

        let recorded = stamps.lock().unwrap_or_else(|e| e.into_inner()).clone();
        assert!(recorded.len() >= 20, "expected >= 20 timestamps, got {}", recorded.len());
        let first_20 = &recorded[..20];
        for (idx, pair) in first_20.windows(2).enumerate() {
            let gap = pair[1].duration_since(pair[0]);
            assert!(
                gap >= MIN_PACER_GAP,
                "burst tick detected at interval {idx}: gap={gap:?}"
            );
        }
        let total = first_20[19].duration_since(first_20[0]);
        assert!(
            (Duration::from_millis(80)..=Duration::from_millis(220)).contains(&total),
            "19-interval elapsed duration out of expected range: {total:?}"
        );
    }

    #[cfg(windows)]
    #[test]
    fn co_create_instance_fallback_and_passthrough() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let co_init = crate::host::function("ole32.dll", "CoInitializeEx").unwrap();
        let co_uninit = crate::host::function("ole32.dll", "CoUninitialize").unwrap();
        // SAFETY: standard COM initialization for this test thread.
        unsafe {
            let co_init: extern "system" fn(*mut c_void, u32) -> HRESULT =
                std::mem::transmute(co_init);
            assert!(co_init(std::ptr::null_mut(), 0) >= 0);
        }

        // Unrelated CLSID must pass through to host ole32.dll and return REGDB_E_CLASSNOTREG.
        let bogus_clsid = Guid::new(0xdead_beef, 0x1111, 0x2222, [0, 1, 2, 3, 4, 5, 6, 7]);
        let mut bogus_out: *mut c_void = std::ptr::null_mut();
        let hr_bogus = CoCreateInstance(
            &bogus_clsid,
            std::ptr::null_mut(),
            CLSCTX_INPROC_SERVER,
            &IID_IMMDEVICE_ENUMERATOR,
            &mut bogus_out,
        );
        assert_ne!(hr_bogus, S_OK);
        assert!(bogus_out.is_null());

        let mut enumerator: *mut c_void = std::ptr::null_mut();
        let hr = CoCreateInstance(
            &CLSID_MMDEVICE_ENUMERATOR,
            std::ptr::null_mut(),
            0x17,
            &IID_IMMDEVICE_ENUMERATOR,
            &mut enumerator,
        );
        assert_eq!(hr, S_OK);
        assert!(!enumerator.is_null());

        // SAFETY: real Win32 auto-reset event handle created on host/Wine.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());

        // SAFETY: runs the full COM contract against either host or virtual fallback endpoint.
        unsafe {
            exercise_enumerator(enumerator, event, || {
                for tick in 0..5 {
                    let wait = WaitForSingleObject(event, 100);
                    assert_eq!(wait, WAIT_OBJECT_0, "spatial audio event timed out at tick {tick}");
                }
            });
            let _ = CloseHandle(event);
            let co_uninit: extern "system" fn() = std::mem::transmute(co_uninit);
            co_uninit();
        }
    }

    #[cfg(windows)]
    #[test]
    fn registry_binds_com_api_set_and_ole32() {
        let expected = CoCreateInstance as *const () as usize;
        assert_ne!(crate::registry::lookup("combase.dll", "CoCreateInstance"), Some(expected));
        if std::env::var_os("VICTORY_VIRTUAL_AUDIO").as_deref() != Some(std::ffi::OsStr::new("1")) {
            assert_ne!(crate::registry::lookup("ole32.dll", "CoCreateInstance"), Some(expected));
            return;
        }
        assert_eq!(
            crate::registry::lookup("api-ms-win-core-com-l1-1-0.dll", "CoCreateInstance"),
            Some(expected)
        );
        assert_eq!(
            crate::registry::lookup("ole32.dll", "CoCreateInstance"),
            Some(expected)
        );
    }
}
