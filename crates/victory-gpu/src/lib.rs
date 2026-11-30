//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg_attr(not(windows), allow(dead_code))]
mod ambient;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod bake_sources;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod cardmeter;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
pub mod descriptor;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod descriptor_fence;
pub mod device;
#[cfg(windows)]
mod drvwatch;
#[cfg(windows)]
mod fpsbox;
#[cfg(windows)]
mod spread;
#[cfg(windows)]
mod draw;
mod drawdebug;
pub mod dxgi;
pub mod fence;
pub mod frame;
#[cfg_attr(not(windows), allow(dead_code))]
mod gpu_copy;
#[cfg_attr(not(windows), allow(dead_code))]
mod heap_pass;
#[cfg(windows)]
pub mod framelog;
#[cfg_attr(not(windows), allow(dead_code))]
mod guard_reentry;
#[cfg(windows)]
mod heap_worker;
#[cfg(windows)]
mod external;
#[cfg(windows)]
mod host;
#[cfg(windows)]
mod over;
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg_attr(not(windows), allow(dead_code))]
mod inject;
#[cfg_attr(not(windows), allow(dead_code))]
mod launch;
pub mod list;
pub mod object;
#[cfg_attr(not(windows), allow(dead_code))]
mod page_writes;
#[cfg_attr(not(windows), allow(dead_code))]
mod parthash;
#[cfg(windows)]
mod reftime;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod partial_minlod;
pub mod pipeline;
#[cfg_attr(not(windows), allow(dead_code))]
mod pipeline_wait;
#[cfg(windows)]
mod plaincopy;
#[cfg(windows)]
mod primitive;
#[cfg(all(windows, feature = "diagnostics"))]
mod profile;
pub mod query;
pub mod queue;
#[cfg(windows)]
mod queue2;
#[cfg_attr(not(windows), allow(dead_code))]
mod razda;
pub mod resource;
pub mod root;
#[cfg(windows)]
mod census;
#[cfg(windows)]
mod sampler;
#[cfg_attr(not(windows), allow(dead_code))]
mod segment_hazard;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
pub mod streamline;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod shadow;
#[cfg_attr(not(windows), allow(dead_code))]
mod stale;
#[cfg(windows)]
mod tiles;
#[cfg_attr(not(windows), allow(dead_code))]
mod timeline;
pub mod signature;
#[cfg(windows)]
mod texture;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod texture_retry;
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) mod vram_sweep;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod texback;
pub mod xmem_stats;

pub use queue::remap_coalesce;
#[cfg(windows)]
pub use host::on_failure;
#[cfg(windows)]
pub use census::title_memory_reserved;
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_view};
#[cfg(windows)]
pub use watch::{
    REQUEST_ALIAS, REQUEST_XMEM, RemapRetry, RemapRetryStats, Remapping, remap_retry_details,
    remap_retry_stats, title_memory_placeholder, title_memory_reading,
    title_memory_remapped, title_memory_remapping, title_memory_written, title_pages_changed,
    title_pages_told, writing as kernel_will_write,
};
