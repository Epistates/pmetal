#![allow(unsafe_code)]

//! Ordered-key GPU greedy and top-k tile sampling (`direct_llm_sample.metal`).
//!
//! - [`logit_key_u32`]: total-order `u32` encoding preserving subnormals,
//!   tying `+0.0` and `-0.0`, mapping any NaN / `+Inf` / `-Inf` to `0xffffffff`,
//!   and reserving `0` for padding.
//! - `greedy_tiles`: 1 SIMD group per 512 vocab entries -> `(max_key, winner_token_id)`.
//! - `sample_tiles`: 1 SIMD group per 256 vocab entries (8 keys/lane in registers)
//!   -> top-`k` `(original_logit_bits, token_id)` pairs per tile (`1 <= k <= 64`).

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState, MTLSize};

use super::set_params;
use crate::arena::{DirectMetalCommandBuffer, MetalWorkspaceArena};
use crate::buffer::{AsMetalBuffer, BufferUsage, MetalBuffer};
use crate::context::MetalContext;
use crate::error::{MetalError, Result};
use crate::kernels::batched_command_buffer::BatchedCommandBuffer;
use crate::pipeline::MathMode;

/// Vocabulary entries processed per SIMD group by `greedy_tiles`.
pub const GREEDY_TILE_WIDTH: usize = 512;
/// Vocabulary entries processed per SIMD group by `sample_tiles`.
pub const SAMPLE_TILE_WIDTH: usize = 256;
/// Maximum `k` supported per tile by `sample_tiles`.
pub const SAMPLE_MAX_K: usize = 64;
/// Sentinel `u32` key emitted for any NaN, `+Inf`, or `-Inf` logit.
pub const NONFINITE_LOGIT_KEY: u32 = 0xffff_ffff;
/// Sentinel token ID emitted in padding slots when a tile holds fewer than `k` tokens.
pub const SAMPLE_PAD_TOKEN_ID: u32 = 0xffff_ffff;

/// Total-order `u32` key mirroring `logit_key(uint bits)` in `direct_llm_sample.metal`.
#[inline]
#[must_use]
pub const fn logit_key_u32(bits: u32) -> u32 {
    let absbits = bits & 0x7fff_ffff;
    if absbits >= 0x7f80_0000 {
        NONFINITE_LOGIT_KEY
    } else if bits > 0x8000_0000 {
        !bits
    } else {
        absbits | 0x8000_0000
    }
}

/// Returns `true` if IEEE-754 `f32` bit pattern is NaN, `+Inf`, or `-Inf`.
#[inline]
#[must_use]
pub const fn is_nonfinite_bits(bits: u32) -> bool {
    (bits & 0x7fff_ffff) >= 0x7f80_0000
}

/// Reduce `greedy_tiles` output pairs `(max_key, winner_token_id)` for one row.
///
/// Rejects rows containing any NaN / `+Inf` / `-Inf` logit (`max_key == 0xffff_ffff`).
/// Breaks exact ties (including `+0.0` vs `-0.0`) toward the lowest token ID.
pub fn cpu_reduce_greedy_tiles(tiles: &[(u32, u32)]) -> Result<u32> {
    if tiles.is_empty() {
        return Err(MetalError::InvalidConfig(
            "empty greedy_tiles output".into(),
        ));
    }
    let mut best_key = 0u32;
    let mut best_tok = SAMPLE_PAD_TOKEN_ID;
    for &(key, tok) in tiles {
        if key == NONFINITE_LOGIT_KEY {
            return Err(MetalError::InvalidConfig(
                "non-finite logit detected by greedy_tiles".into(),
            ));
        }
        if key > best_key || (key == best_key && tok < best_tok) {
            best_key = key;
            best_tok = tok;
        }
    }
    if best_tok == SAMPLE_PAD_TOKEN_ID {
        return Err(MetalError::InvalidConfig(
            "greedy_tiles produced no valid token".into(),
        ));
    }
    Ok(best_tok)
}

/// Merge `sample_tiles` output pairs `(original_logit_bits, token_id)` for one row
/// into the exact global top-`k` `(original_logit_bits, token_id)` pairs ordered by
/// descending `logit_key_u32(bits)` and ascending `token_id`.
///
/// Rejects rows containing any NaN / `+Inf` / `-Inf` logit.
pub fn cpu_merge_sample_tiles(tiles: &[(u32, u32)], k: usize) -> Result<Vec<(u32, u32)>> {
    if k == 0 || k > SAMPLE_MAX_K {
        return Err(MetalError::InvalidConfig(format!(
            "sample_tiles k must be in 1..={SAMPLE_MAX_K}, got {k}"
        )));
    }
    let mut candidates = Vec::with_capacity(tiles.len());
    for &(bits, tok) in tiles {
        if tok == SAMPLE_PAD_TOKEN_ID {
            continue;
        }
        if is_nonfinite_bits(bits) {
            return Err(MetalError::InvalidConfig(
                "non-finite logit detected by sample_tiles".into(),
            ));
        }
        candidates.push((bits, tok));
    }
    candidates.sort_by(|&(ba, ta), &(bb, tb)| {
        logit_key_u32(bb)
            .cmp(&logit_key_u32(ba))
            .then_with(|| ta.cmp(&tb))
    });
    candidates.truncate(k);
    Ok(candidates)
}

/// Precompiled ordered-key GPU sampling pipelines for single-command-buffer reuse.
pub struct OrderedSamplePipelines {
    greedy_tiles: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    sample_tiles: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl OrderedSamplePipelines {
    /// Compile or fetch cached `greedy_tiles` and `sample_tiles` pipelines.
    pub fn compile(ctx: &MetalContext) -> Result<Self> {
        let mut cache = ctx.pipeline_cache_mut();
        let greedy_tiles = cache.get_or_create_pipeline_with_mode(
            ctx.device(),
            "greedy_tiles",
            None,
            MathMode::Safe,
        )?;
        let sample_tiles = cache.get_or_create_pipeline_with_mode(
            ctx.device(),
            "sample_tiles",
            None,
            MathMode::Safe,
        )?;
        Ok(Self {
            greedy_tiles,
            sample_tiles,
        })
    }

    /// Encode `greedy_tiles` reading `logits[vocab_size]` from `arena` into
    /// `tiles_buf` (`ceil(vocab_size / 512)` pairs of `(max_key, token_id)`).
    pub fn encode_greedy_tiles(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        logits_off: usize,
        vocab_size: usize,
        tiles_buf: &MetalBuffer<u32>,
    ) -> Result<usize> {
        let num_tiles = vocab_size.div_ceil(GREEDY_TILE_WIDTH);
        if vocab_size == 0 || tiles_buf.len() < num_tiles * 2 {
            return Err(MetalError::InvalidConfig(
                "encode_greedy_tiles invalid vocab_size or output buffer length".into(),
            ));
        }
        let ab = arena.metal_buffer();
        let vocab_u32 = vocab_size as u32;
        cmd.encode_dispatch(
            &self.greedy_tiles,
            &[
                (0, ab, logits_off, vocab_size * 4, false),
                (1, tiles_buf.as_metal_buffer(), 0, num_tiles * 8, true),
            ],
            &[(2, &vocab_u32.to_le_bytes())],
            MTLSize {
                width: num_tiles,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(num_tiles)
    }

    /// Encode `sample_tiles` reading `logits[vocab_size]` from `arena` into
    /// `tiles_buf` (`ceil(vocab_size / 256) * k` pairs of `(logit_bits, token_id)`).
    pub fn encode_sample_tiles(
        &self,
        cmd: &mut DirectMetalCommandBuffer,
        arena: &MetalWorkspaceArena,
        logits_off: usize,
        vocab_size: usize,
        k: usize,
        tiles_buf: &MetalBuffer<u32>,
    ) -> Result<usize> {
        if vocab_size == 0 || k == 0 || k > SAMPLE_MAX_K {
            return Err(MetalError::InvalidConfig(format!(
                "encode_sample_tiles invalid shape (vocab={vocab_size}, k={k})"
            )));
        }
        let num_tiles = vocab_size.div_ceil(SAMPLE_TILE_WIDTH);
        let needed_u32 = num_tiles * k * 2;
        if tiles_buf.len() < needed_u32 {
            return Err(MetalError::BufferSizeMismatch {
                expected: needed_u32 * 4,
                actual: tiles_buf.len() * 4,
            });
        }
        let ab = arena.metal_buffer();
        let shape = [vocab_size as u32, k as u32];
        let shape_bytes = [
            shape[0].to_le_bytes()[0],
            shape[0].to_le_bytes()[1],
            shape[0].to_le_bytes()[2],
            shape[0].to_le_bytes()[3],
            shape[1].to_le_bytes()[0],
            shape[1].to_le_bytes()[1],
            shape[1].to_le_bytes()[2],
            shape[1].to_le_bytes()[3],
        ];
        cmd.encode_dispatch(
            &self.sample_tiles,
            &[
                (0, ab, logits_off, vocab_size * 4, false),
                (1, tiles_buf.as_metal_buffer(), 0, needed_u32 * 4, true),
            ],
            &[(2, &shape_bytes)],
            MTLSize {
                width: num_tiles,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        )?;
        Ok(num_tiles)
    }

    /// Run `greedy_tiles` on standalone `logits` `[batch, vocab_size]` and
    /// return tile `(max_key, winner_token_id)` pairs per row.
    pub fn run_greedy_tiles(
        &self,
        ctx: &Arc<MetalContext>,
        logits: &MetalBuffer<f32>,
        batch: usize,
        vocab_size: usize,
    ) -> Result<Vec<Vec<(u32, u32)>>> {
        if batch == 0 || vocab_size == 0 || logits.len() < batch * vocab_size {
            return Err(MetalError::InvalidConfig(
                "run_greedy_tiles invalid dimensions".into(),
            ));
        }
        let num_tiles = vocab_size.div_ceil(GREEDY_TILE_WIDTH);
        let out = MetalBuffer::<u32>::zeros(ctx, batch * num_tiles * 2, BufferUsage::Shared)?;
        let vocab_u32 = vocab_size as u32;
        let mut cmd = BatchedCommandBuffer::new(Arc::clone(ctx))?;
        let enc = cmd.encoder_mut()?;
        enc.setComputePipelineState(&self.greedy_tiles);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(logits.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 1);
        }
        set_params(enc, &vocab_u32, 2);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_tiles,
                height: batch,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        cmd.add_dispatch();
        cmd.execute()?;
        let raw = out.to_vec()?;
        Ok((0..batch)
            .map(|r| {
                let base = r * num_tiles * 2;
                (0..num_tiles)
                    .map(|t| (raw[base + t * 2], raw[base + t * 2 + 1]))
                    .collect()
            })
            .collect())
    }

    /// Run `sample_tiles` on standalone `logits` `[batch, vocab_size]` and
    /// return raw `(original_logit_bits, token_id)` pairs per row.
    pub fn run_sample_tiles(
        &self,
        ctx: &Arc<MetalContext>,
        logits: &MetalBuffer<f32>,
        batch: usize,
        vocab_size: usize,
        k: usize,
    ) -> Result<Vec<Vec<(u32, u32)>>> {
        if batch == 0
            || vocab_size == 0
            || k == 0
            || k > SAMPLE_MAX_K
            || logits.len() < batch * vocab_size
        {
            return Err(MetalError::InvalidConfig(
                "run_sample_tiles invalid dimensions".into(),
            ));
        }
        let num_tiles = vocab_size.div_ceil(SAMPLE_TILE_WIDTH);
        let out = MetalBuffer::<u32>::zeros(ctx, batch * num_tiles * k * 2, BufferUsage::Shared)?;
        let shape = [vocab_size as u32, k as u32];
        let mut cmd = BatchedCommandBuffer::new(Arc::clone(ctx))?;
        let enc = cmd.encoder_mut()?;
        enc.setComputePipelineState(&self.sample_tiles);
        unsafe {
            enc.setBuffer_offset_atIndex(Some(logits.as_metal_buffer()), 0, 0);
            enc.setBuffer_offset_atIndex(Some(out.as_metal_buffer()), 0, 1);
        }
        set_params(enc, &shape, 2);
        enc.dispatchThreadgroups_threadsPerThreadgroup(
            MTLSize {
                width: num_tiles,
                height: batch,
                depth: 1,
            },
            MTLSize {
                width: 32,
                height: 1,
                depth: 1,
            },
        );
        cmd.add_dispatch();
        cmd.execute()?;
        let raw = out.to_vec()?;
        Ok((0..batch)
            .map(|r| {
                let row_pairs = num_tiles * k;
                let base = r * row_pairs * 2;
                (0..row_pairs)
                    .map(|i| (raw[base + i * 2], raw[base + i * 2 + 1]))
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_tiles_matches_cpu_exact_bits_nan_inf_and_signed_zero_ties() {
        let ctx = MetalContext::global().expect("MetalContext");
        let pipe = OrderedSamplePipelines::compile(&ctx).expect("compile sample pipelines");

        // Multi-tile vocabulary with subnormals, -0.0 / +0.0 ties, negative values, duplicates.
        let vocab = 613usize;
        let mut logits = vec![-12.5f32; vocab];
        let mut s = 0x1234_5678_9abc_def0u64;
        for (i, slot) in logits.iter_mut().enumerate() {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let mag = ((s >> 40) as f32) / (1u32 << 24) as f32;
            *slot = if i % 11 == 0 {
                -mag * 5.0
            } else {
                (mag - 0.5) * 2.0
            };
        }
        // Plant exact +0.0 / -0.0 ties across tiles and subnormals.
        logits[10] = f32::from_bits(0x8000_0000); // -0.0
        logits[260] = f32::from_bits(0x0000_0000); // +0.0
        logits[520] = f32::from_bits(0x0000_0001); // +subnormal
        logits[17] = 7.25;
        logits[271] = 7.25; // exact tie across tiles -> token 17 wins first
        logits[590] = 9.5;
        logits[301] = 8.125;

        let buf = MetalBuffer::from_slice(&ctx, &logits, BufferUsage::Shared).expect("buf");
        let k = 24usize;
        let gpu_tiles = pipe
            .run_sample_tiles(&ctx, &buf, 1, vocab, k)
            .expect("run_sample_tiles");
        let gpu_top = cpu_merge_sample_tiles(&gpu_tiles[0], k).expect("merge");

        // CPU exact reference using identical total-order key and lowest token ID tie-break.
        let mut cpu_all: Vec<(u32, u32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (v.to_bits(), i as u32))
            .collect();
        cpu_all.sort_by(|&(ba, ta), &(bb, tb)| {
            logit_key_u32(bb)
                .cmp(&logit_key_u32(ba))
                .then_with(|| ta.cmp(&tb))
        });
        cpu_all.truncate(k);
        assert_eq!(
            gpu_top, cpu_all,
            "sample_tiles exact (logit_bits, token_id) mismatch"
        );

        // Verify greedy_tiles agrees on finite logits.
        let g_tiles = pipe
            .run_greedy_tiles(&ctx, &buf, 1, vocab)
            .expect("run_greedy_tiles");
        assert_eq!(cpu_reduce_greedy_tiles(&g_tiles[0]).expect("greedy"), 590);

        // Verify signed zero tie-break (-0.0 at index 10 beats +0.0 at index 260).
        let mut zeros = vec![-5.0f32; 300];
        zeros[10] = -0.0;
        zeros[260] = 0.0;
        let zbuf = MetalBuffer::from_slice(&ctx, &zeros, BufferUsage::Shared).expect("zbuf");
        let z_sample = pipe
            .run_sample_tiles(&ctx, &zbuf, 1, 300, 4)
            .expect("z sample");
        let z_top = cpu_merge_sample_tiles(&z_sample[0], 4).expect("z merge");
        assert_eq!(z_top[0], ((-0.0f32).to_bits(), 10));
        assert_eq!(z_top[1], ((0.0f32).to_bits(), 260));
        let z_greedy = pipe
            .run_greedy_tiles(&ctx, &zbuf, 1, 300)
            .expect("z greedy");
        assert_eq!(cpu_reduce_greedy_tiles(&z_greedy[0]).expect("z g"), 10);

        // Verify NaN, +Inf, -Inf are all mapped to 0xffffffff and rejected cleanly.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(logit_key_u32(bad.to_bits()), NONFINITE_LOGIT_KEY);
            let mut bvec = vec![0.5f32; 520];
            bvec[515] = bad;
            let bbuf = MetalBuffer::from_slice(&ctx, &bvec, BufferUsage::Shared).expect("bbuf");
            let bt = pipe
                .run_sample_tiles(&ctx, &bbuf, 1, 520, 4)
                .expect("bad sample");
            assert!(cpu_merge_sample_tiles(&bt[0], 4).is_err());
            let bg = pipe
                .run_greedy_tiles(&ctx, &bbuf, 1, 520)
                .expect("bad greedy");
            assert!(cpu_reduce_greedy_tiles(&bg[0]).is_err());
        }
    }
}
