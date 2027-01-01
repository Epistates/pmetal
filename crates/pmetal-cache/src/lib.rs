//! KV caches, prefix reuse and speculative-decoding state for PMetal's
//! decoder models.
//!
//! `pmetal-runtime` owns the arrays, the ops and the fused kernels; this crate
//! holds the state a decoder carries from one step to the next:
//!
//! - [`kv_cache`]: KV caches (dense, rotating, quantized, TurboQuant,
//!   recurrent state) and the batched view of several sequences' caches
//! - [`paged_kv`]: Global exact-LRU KV block pool (`GlobalKvBlockPool`) and
//!   layer cache planner
//! - [`paged_prefix`]: Unified block-paged RAM + SSD prefix cache with rolling
//!   SHA-256 block chains
//! - [`prefix_cache`]: reuse of a shared prompt prefix across requests
//! - [`prefix_disk`]: SSD-backed spill and reload tier for `PrefixCache`
//! - [`save_points`]: interior grid save-point planning and canonical JSON
//! - [`sparse_kv_store`]: 16 KiB page-aligned SSD sparse KV offload store
//! - [`speculative`]: the state a target model records for speculative
//!   decoding

#![warn(missing_docs)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]
pub mod kv_cache;
pub mod paged_kv;
pub mod paged_prefix;
mod pmkv;
mod pmkv_aead;
pub mod prefix_cache;
pub mod prefix_disk;
mod radix_index;
pub mod save_points;
pub mod sparse_kv_store;
pub mod speculative;

#[cfg(any(test, feature = "test-utils"))]
pub mod test_utils;

pub use kv_cache::*;
pub use paged_kv::*;
pub use paged_prefix::*;
pub use prefix_cache::*;
pub use prefix_disk::*;
pub use save_points::*;
pub use sparse_kv_store::*;
pub use speculative::*;

/// Compiles the code blocks in `README.md` as doctests, so the crate's front
/// page cannot drift away from its API. `cfg(doctest)` keeps the item out of
/// the rendered docs and out of every normal build.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;
