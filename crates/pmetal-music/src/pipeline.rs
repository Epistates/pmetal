//! End-to-end ACE-Music-V1-Flash composition pipeline (`pipeline.rs`).

use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::time::Instant;

use pmetal_hub::{DownloadOptions, download_ace_music_model, verify_model_dir};
use pmetal_runtime::compat::Array;
use pmetal_vocoder::audio::to_pcm16;

use crate::config::{MusicPipelineConfig, MusicPrecision, MusicRequest};
use crate::contract::{DitCondition, PlanMetadata};
use crate::decoder::AceMusicAudioDecoder;
use crate::dit::AceMusicDit;
use crate::error::{MusicError, Result};
use crate::lm::{AceMusicLm, LmStage, LmStageEvent};
use crate::timeline::{CHANNELS, MusicTimeline, SAMPLE_RATE};

/// High-level streaming progress events emitted during [`AceMusicPipeline::compose`].
#[derive(Debug, Clone)]
pub enum MusicEvent {
    /// Plan metadata parsed after `<think>...</think>`.
    Metadata {
        /// Parsed YAML metadata.
        metadata: PlanMetadata,
        /// Conditions sent to the DiT text encoders.
        condition: Box<DitCondition>,
    },
    /// Incremental ABC score text decoded so far.
    AbcDelta {
        /// ABC score text without `<abc>`/`</abc>` tags.
        text: String,
    },
    /// Newly generated 25 Hz semantic music codes (`0..32768`).
    MusicTokens {
        /// Newly committed semantic codes.
        tokens: Vec<i32>,
    },
    /// One LM stage completed.
    StageEnd {
        /// Stage kind (`plan`, `abc`, or `music`).
        stage: LmStage,
        /// Token count in the stage.
        tokens: usize,
        /// Elapsed stage seconds.
        seconds: f64,
    },
    /// Newly decoded 48 kHz stereo PCM16 samples (`[L0, R0, L1, R1, ...]`).
    PcmChunk {
        /// Sample rate (`48_000`).
        sample_rate: u32,
        /// Channel count (`2`).
        channels: u16,
        /// Interleaved 16-bit PCM samples.
        samples: Vec<i16>,
    },
}

/// Complete composition output from [`AceMusicPipeline::compose`].
#[derive(Debug, Clone)]
pub struct MusicReport {
    /// Raw `<think>...</think>` YAML plan block.
    pub plan_text: String,
    /// Parsed structured plan metadata.
    pub metadata: PlanMetadata,
    /// Conditioning sent to the DiT.
    pub condition: DitCondition,
    /// Optional ABC musical score.
    pub abc_score: Option<String>,
    /// Generated 25 Hz semantic music token codes (`0..32768`).
    pub music_tokens: Vec<i32>,
    /// Audio sample rate (`48_000`).
    pub sample_rate: u32,
    /// Audio channel count (`2`).
    pub channels: u16,
    /// Interleaved stereo 16-bit PCM samples (`[L0, R0, L1, R1, ...]`).
    pub pcm_i16: Vec<i16>,
    /// Total end-to-end wall-clock generation time in seconds.
    pub seconds_elapsed: f64,
}

impl MusicReport {
    /// Synthesized duration in seconds from PCM sample count.
    pub fn duration_seconds(&self) -> f64 {
        let frames = self.pcm_i16.len() / usize::from(self.channels.max(1));
        (frames as f64) / f64::from(self.sample_rate.max(1))
    }

    /// Encode `pcm_i16` into a complete RIFF/WAVE 16-bit PCM byte buffer.
    pub fn to_wav_bytes(&self) -> Vec<u8> {
        write_wav_pcm16_interleaved(&self.pcm_i16, self.sample_rate, self.channels)
    }

    /// Write the generated audio as a WAV file to `path`.
    pub fn write_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        let wav = self.to_wav_bytes();
        std::fs::write(path, wav)?;
        Ok(())
    }
}

enum EngineStorage {
    Resident {
        lm: Box<AceMusicLm>,
        dit: Box<AceMusicDit>,
        decoder: Box<AceMusicAudioDecoder>,
    },
    Staged,
}

/// Unified ACE-Music-V1-Flash text-to-song composition pipeline.
pub struct AceMusicPipeline {
    root_dir: PathBuf,
    lm_dir: PathBuf,
    drafter_dir: Option<PathBuf>,
    dit_dir: PathBuf,
    decoder_dir: PathBuf,
    config: MusicPipelineConfig,
    storage: EngineStorage,
}

impl AceMusicPipeline {
    /// Download (selectively, skipping redundant LM quant variants) and load an
    /// ACE-Music bundle from HuggingFace Hub or the local cache.
    pub async fn from_pretrained(
        model_id: &str,
        config: MusicPipelineConfig,
        download_opts: &DownloadOptions,
    ) -> Result<Self> {
        let include_drafter =
            config.use_drafter && (config.draft_text_tokens > 0 || config.draft_music_tokens > 0);
        let root = download_ace_music_model(
            model_id,
            Some(config.precision.lm_subdir()),
            include_drafter,
            download_opts,
        )
        .await?;
        Self::from_dir(root, config)
    }

    /// Load an already-downloaded ACE-Music bundle directory.
    pub fn from_dir(root_dir: impl AsRef<Path>, config: MusicPipelineConfig) -> Result<Self> {
        let root_dir = root_dir.as_ref().to_path_buf();
        let report = verify_model_dir(&root_dir);
        if !report.is_complete() {
            return Err(MusicError::MissingComponent(format!(
                "{}: {}",
                root_dir.display(),
                report.problems.join("; ")
            )));
        }

        let lm_dir = resolve_lm_dir(&root_dir, config.precision)?;
        let drafter_candidate = root_dir.join("drafter");
        let drafter_dir = (config.use_drafter
            && drafter_candidate.join("model.safetensors").is_file()
            && drafter_candidate.join("config.json").is_file())
        .then_some(drafter_candidate);
        let dit_dir = root_dir.join("dit");
        let decoder_dir = root_dir.join("decoder");

        let storage = if config.staged {
            EngineStorage::Staged
        } else {
            let lm = AceMusicLm::load(
                &lm_dir,
                drafter_dir.as_deref(),
                config.precision,
                config.loop_depth,
                config.draft_text_tokens,
                config.draft_music_tokens,
            )?;
            let dit =
                AceMusicDit::load(&dit_dir, config.precision, config.on_demand_text_encoders)?;
            let decoder = AceMusicAudioDecoder::load(&decoder_dir, config.decoder_fp32)?;
            EngineStorage::Resident {
                lm: Box::new(lm),
                dit: Box::new(dit),
                decoder: Box::new(decoder),
            }
        };

        Ok(Self {
            root_dir,
            lm_dir,
            drafter_dir,
            dit_dir,
            decoder_dir,
            config,
            storage,
        })
    }

    /// Root bundle directory path.
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Pipeline loading configuration.
    pub fn config(&self) -> &MusicPipelineConfig {
        &self.config
    }

    /// Compose a complete song from `request`, optionally emitting streaming events.
    pub fn compose(
        &mut self,
        request: &MusicRequest,
        mut on_event: Option<&mut dyn FnMut(MusicEvent)>,
    ) -> Result<MusicReport> {
        request.validate()?;
        let started = Instant::now();

        match &mut self.storage {
            EngineStorage::Resident { lm, dit, decoder } => {
                if request.streaming && request.music {
                    compose_resident_streaming(request, lm, dit, decoder, &mut on_event, started)
                } else {
                    compose_resident_batch(request, lm, dit, decoder, &mut on_event, started)
                }
            }
            EngineStorage::Staged => compose_staged(
                request,
                &self.lm_dir,
                self.drafter_dir.as_deref(),
                &self.dit_dir,
                &self.decoder_dir,
                &self.config,
                &mut on_event,
                started,
            ),
        }
    }
}

fn emit(cb: &mut Option<&mut dyn FnMut(MusicEvent)>, ev: MusicEvent) {
    if let Some(f) = cb.as_deref_mut() {
        f(ev);
    }
}

fn forward_lm_event(ev: LmStageEvent, cb: &mut Option<&mut dyn FnMut(MusicEvent)>) {
    let mapped = match ev {
        LmStageEvent::Metadata {
            metadata,
            condition,
        } => MusicEvent::Metadata {
            metadata,
            condition,
        },
        LmStageEvent::AbcDelta { text } => MusicEvent::AbcDelta { text },
        LmStageEvent::MusicTokens { tokens } => MusicEvent::MusicTokens { tokens },
        LmStageEvent::StageEnd {
            stage,
            tokens,
            seconds,
        } => MusicEvent::StageEnd {
            stage,
            tokens,
            seconds,
        },
    };
    emit(cb, mapped);
}

fn compose_resident_streaming(
    request: &MusicRequest,
    lm: &mut AceMusicLm,
    dit: &mut AceMusicDit,
    decoder: &AceMusicAudioDecoder,
    on_event: &mut Option<&mut dyn FnMut(MusicEvent)>,
    started: Instant,
) -> Result<MusicReport> {
    let mut timeline = MusicTimeline::new(request.redo, request.seed);
    let mut active_condition: Option<DitCondition> = None;
    let mut pcm_i16 = Vec::new();
    let mut synth_err: Option<MusicError> = None;

    let stage_result = lm.run_stages(request, &mut |ev| {
        if let LmStageEvent::Metadata { ref condition, .. } = ev {
            active_condition = Some((**condition).clone());
        }
        if let LmStageEvent::MusicTokens { ref tokens } = ev {
            timeline.push_tokens(tokens);
            let cond = active_condition
                .clone()
                .unwrap_or_else(|| default_fallback_condition(request));
            if let Err(e) = drain_ready_windows(
                &mut timeline,
                dit,
                decoder,
                &cond,
                request,
                &mut pcm_i16,
                &mut |chunk| emit(on_event, chunk),
            ) {
                synth_err = Some(e);
                return ControlFlow::Break(());
            }
        }
        forward_lm_event(ev, on_event);
        ControlFlow::Continue(())
    })?;

    if let Some(err) = synth_err {
        return Err(err);
    }

    timeline.finish();
    let condition = stage_result.condition.clone();
    drain_ready_windows(
        &mut timeline,
        dit,
        decoder,
        &condition,
        request,
        &mut pcm_i16,
        &mut |chunk| emit(on_event, chunk),
    )?;

    Ok(MusicReport {
        plan_text: stage_result.plan_text,
        metadata: stage_result.metadata,
        condition: stage_result.condition,
        abc_score: stage_result.abc_score,
        music_tokens: stage_result.music_tokens,
        sample_rate: SAMPLE_RATE,
        channels: CHANNELS,
        pcm_i16,
        seconds_elapsed: started.elapsed().as_secs_f64(),
    })
}

fn compose_resident_batch(
    request: &MusicRequest,
    lm: &mut AceMusicLm,
    dit: &mut AceMusicDit,
    decoder: &AceMusicAudioDecoder,
    on_event: &mut Option<&mut dyn FnMut(MusicEvent)>,
    started: Instant,
) -> Result<MusicReport> {
    let stage_result = lm.run_stages(request, &mut |ev| {
        forward_lm_event(ev, on_event);
        ControlFlow::Continue(())
    })?;

    let pcm_i16 = if request.music && !stage_result.music_tokens.is_empty() {
        let empty_ref = Array::zeros_f32(&[0, 128]);
        let (latent, _) = dit.generate(
            &stage_result.music_tokens,
            &stage_result.condition,
            &empty_ref,
            request.seed,
            0,
            request.sampler,
            request.steps,
            request.cfg_scale,
            true,
            false,
        )?;
        let pcm_arr = decoder.decode(&latent, 0)?;
        let samples = to_pcm16(&pcm_arr)?;
        if !samples.is_empty() {
            emit(
                on_event,
                MusicEvent::PcmChunk {
                    sample_rate: SAMPLE_RATE,
                    channels: CHANNELS,
                    samples: samples.clone(),
                },
            );
        }
        samples
    } else {
        Vec::new()
    };

    Ok(MusicReport {
        plan_text: stage_result.plan_text,
        metadata: stage_result.metadata,
        condition: stage_result.condition,
        abc_score: stage_result.abc_score,
        music_tokens: stage_result.music_tokens,
        sample_rate: SAMPLE_RATE,
        channels: CHANNELS,
        pcm_i16,
        seconds_elapsed: started.elapsed().as_secs_f64(),
    })
}

#[expect(clippy::too_many_arguments)]
fn compose_staged(
    request: &MusicRequest,
    lm_dir: &Path,
    drafter_dir: Option<&Path>,
    dit_dir: &Path,
    decoder_dir: &Path,
    config: &MusicPipelineConfig,
    on_event: &mut Option<&mut dyn FnMut(MusicEvent)>,
    started: Instant,
) -> Result<MusicReport> {
    // Stage 1: Load LM + Drafter -> generate plan, abc, and semantic music tokens -> drop.
    let stage_result = {
        let mut lm = AceMusicLm::load(
            lm_dir,
            drafter_dir,
            config.precision,
            config.loop_depth,
            config.draft_text_tokens,
            config.draft_music_tokens,
        )?;
        lm.run_stages(request, &mut |ev| {
            forward_lm_event(ev, on_event);
            ControlFlow::Continue(())
        })?
    };

    let mut pcm_i16 = Vec::new();
    if request.music && !stage_result.music_tokens.is_empty() {
        // Stage 2: Load DiT -> synthesize latents -> drop before audio decoder loads.
        let full_latent = {
            let mut dit =
                AceMusicDit::load(dit_dir, config.precision, config.on_demand_text_encoders)?;
            if request.streaming {
                let mut timeline = MusicTimeline::new(request.redo, request.seed);
                timeline.push_tokens(&stage_result.music_tokens);
                timeline.finish();
                let noop = |lat: &Array, _start: usize| {
                    Ok(Array::zeros_f32(&[
                        lat.dim(0) * crate::timeline::SAMPLES_PER_FRAME as i32,
                        2,
                    ]))
                };
                while let Some(spec) = timeline.next_window() {
                    let seed = timeline.window_seed();
                    let ref_lat = timeline.reference(&spec)?;
                    let win_tokens = timeline.window_tokens(&spec).to_vec();
                    let (win_lat, _) = dit.generate(
                        &win_tokens,
                        &stage_result.condition,
                        &ref_lat,
                        seed,
                        spec.redo,
                        request.sampler,
                        request.steps,
                        request.cfg_scale,
                        false,
                        request.fixed_window,
                    )?;
                    let _ = timeline.accept(&spec, &win_lat, &noop)?;
                }
                timeline
                    .take_latent()
                    .unwrap_or_else(|| Array::zeros_f32(&[0, 128]))
            } else {
                let empty_ref = Array::zeros_f32(&[0, 128]);
                let (latent, _) = dit.generate(
                    &stage_result.music_tokens,
                    &stage_result.condition,
                    &empty_ref,
                    request.seed,
                    0,
                    request.sampler,
                    request.steps,
                    request.cfg_scale,
                    true,
                    false,
                )?;
                latent
            }
        };

        // Stage 3: Load Audio Decoder -> decode 48 kHz stereo PCM -> drop.
        if full_latent.dim(0) > 0 {
            let decoder = AceMusicAudioDecoder::load(decoder_dir, config.decoder_fp32)?;
            let pcm_arr = decoder.decode(&full_latent, 0)?;
            pcm_i16 = to_pcm16(&pcm_arr)?;
            if !pcm_i16.is_empty() {
                emit(
                    on_event,
                    MusicEvent::PcmChunk {
                        sample_rate: SAMPLE_RATE,
                        channels: CHANNELS,
                        samples: pcm_i16.clone(),
                    },
                );
            }
        }
    }

    Ok(MusicReport {
        plan_text: stage_result.plan_text,
        metadata: stage_result.metadata,
        condition: stage_result.condition,
        abc_score: stage_result.abc_score,
        music_tokens: stage_result.music_tokens,
        sample_rate: SAMPLE_RATE,
        channels: CHANNELS,
        pcm_i16,
        seconds_elapsed: started.elapsed().as_secs_f64(),
    })
}

fn drain_ready_windows(
    timeline: &mut MusicTimeline,
    dit: &mut AceMusicDit,
    decoder: &AceMusicAudioDecoder,
    condition: &DitCondition,
    request: &MusicRequest,
    pcm_out: &mut Vec<i16>,
    emit_event: &mut dyn FnMut(MusicEvent),
) -> Result<()> {
    while let Some(spec) = timeline.next_window() {
        let seed = timeline.window_seed();
        let ref_lat = timeline.reference(&spec)?;
        let win_tokens = timeline.window_tokens(&spec).to_vec();
        let (win_lat, _) = dit.generate(
            &win_tokens,
            condition,
            &ref_lat,
            seed,
            spec.redo,
            request.sampler,
            request.steps,
            request.cfg_scale,
            false,
            request.fixed_window,
        )?;
        if let Some(pcm_arr) =
            timeline.accept(&spec, &win_lat, &|lat, start| decoder.decode(lat, start))?
        {
            let chunk = to_pcm16(&pcm_arr)?;
            if !chunk.is_empty() {
                pcm_out.extend_from_slice(&chunk);
                emit_event(MusicEvent::PcmChunk {
                    sample_rate: SAMPLE_RATE,
                    channels: CHANNELS,
                    samples: chunk,
                });
            }
        }
    }
    Ok(())
}

fn default_fallback_condition(request: &MusicRequest) -> DitCondition {
    let lyrics = if crate::contract::is_instrumental_lyric(&request.lyrics) {
        "[Instrumental]".to_string()
    } else {
        request.lyrics.trim().to_string()
    };
    let duration_seconds = request.duration.unwrap_or(0.0);
    DitCondition {
        caption: request.caption.trim().to_string(),
        lyrics,
        duration_seconds,
        bpm: request.bpm,
        timesignature: request.timesignature.clone(),
        keyscale: request.keyscale.clone(),
        vocal_language: Some(crate::contract::dit_language(None, &request.lyrics)),
    }
}

fn resolve_lm_dir(root: &Path, preferred: MusicPrecision) -> Result<PathBuf> {
    let first = root.join(preferred.lm_subdir());
    if first.join("config.json").is_file() {
        return Ok(first);
    }
    for dir in ["lm-mlx-4bit", "lm-mlx-8bit", "lm"] {
        let candidate = root.join(dir);
        if candidate.join("config.json").is_file() {
            return Ok(candidate);
        }
    }
    Err(MusicError::MissingComponent(format!(
        "no ACE-Music LM directory found under {}",
        root.display()
    )))
}

fn write_wav_pcm16_interleaved(samples: &[i16], sample_rate: u32, channels: u16) -> Vec<u8> {
    let ch = u32::from(channels.max(1));
    let block_align = channels.max(1) * 2;
    let byte_rate = sample_rate * ch * 2;
    let data_bytes = samples.len() * 2;
    let data_len = u32::try_from(data_bytes).expect("WAV payload exceeds 4 GiB RIFF limit");
    let riff_size = data_len + 36;

    let mut out = Vec::with_capacity(44 + data_bytes);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.max(1).to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}
