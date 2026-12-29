//! `pmetal compose`: native Apple Silicon text-to-song generation with ACE-Music-V1-Flash.

use std::path::Path;

use anyhow::Context;
use pmetal_core::jobs::ComposeSpec;
use pmetal_hub::DownloadOptions;
use pmetal_music::{
    AceMusicPipeline, DitSamplerKind, MusicEvent, MusicPipelineConfig, MusicPrecision, MusicRequest,
};

pub(crate) async fn run_compose(spec: ComposeSpec) -> anyhow::Result<()> {
    let output_path = crate::commands::validate_output_path(&spec.output, "--output")?;
    let precision = MusicPrecision::parse(&spec.precision).map_err(anyhow::Error::msg)?;
    let sampler = DitSamplerKind::parse(&spec.sampler).map_err(anyhow::Error::msg)?;

    let score = match spec.score.as_deref() {
        Some(raw) if Path::new(raw).is_file() => Some(
            std::fs::read_to_string(raw)
                .with_context(|| format!("failed to read ABC score file `{raw}`"))?,
        ),
        Some(raw) => Some(raw.to_string()),
        None => None,
    };

    let pipe_cfg = MusicPipelineConfig {
        precision,
        loop_depth: spec.loop_depth,
        use_drafter: !spec.no_drafter,
        on_demand_text_encoders: !spec.resident_text_encoders,
        staged: spec.staged,
        decoder_fp32: spec.decoder_fp32,
        ..MusicPipelineConfig::default()
    };

    let model_path = Path::new(&spec.model);
    let mut pipeline = if model_path.is_dir() {
        tracing::info!("Loading ACE-Music bundle from {}", model_path.display());
        let dir = model_path.to_path_buf();
        let display_model = spec.model.clone();
        tokio::task::spawn_blocking(move || AceMusicPipeline::from_dir(&dir, pipe_cfg))
            .await
            .context("ACE-Music load task panicked")?
            .with_context(|| format!("failed to load ACE-Music model from '{display_model}'"))?
    } else {
        tracing::info!("Resolving ACE-Music model '{}'", spec.model);
        let dl_opts = DownloadOptions::default();
        AceMusicPipeline::from_pretrained(&spec.model, pipe_cfg, &dl_opts)
            .await
            .with_context(|| format!("failed to load ACE-Music model '{}'", spec.model))?
    };

    let mut request = MusicRequest::new(spec.caption);
    request.lyrics = spec.lyrics;
    request.duration = spec.duration;
    request.max_duration = spec.max_duration;
    request.bpm = spec.bpm;
    request.keyscale = spec.keyscale;
    request.timesignature = spec.timesignature;
    request.score = score;
    request.abc = !spec.no_abc;
    request.music = !spec.no_music;
    request.seed = spec.seed;
    request.redo = spec.redo;
    request.sampler = sampler;
    request.steps = spec.steps;
    request.cfg_scale = spec.cfg_scale;
    request.streaming = !spec.full_context;
    request.fixed_window = spec.fixed_window;

    let want_music = request.music;
    let (report, total_pcm_samples) = tokio::task::spawn_blocking(move || {
        let mut total_pcm_samples = 0usize;
        let report = pipeline.compose(
            &request,
            Some(&mut |ev| match ev {
                MusicEvent::Metadata { metadata, .. } => {
                    println!(
                        "Plan: duration={:?}s bpm={:?} key={:?} ts={:?} lang={:?}",
                        metadata.duration,
                        metadata.bpm,
                        metadata.keyscale,
                        metadata.timesignature,
                        metadata.language
                    );
                }
                MusicEvent::StageEnd {
                    stage,
                    tokens,
                    seconds,
                } => {
                    println!("Stage {stage:?}: {tokens} tokens in {seconds:.2}s");
                }
                MusicEvent::PcmChunk { samples, .. } => {
                    total_pcm_samples += samples.len() / 2;
                }
                MusicEvent::AbcDelta { .. } | MusicEvent::MusicTokens { .. } => {}
            }),
        )?;
        Ok::<_, anyhow::Error>((report, total_pcm_samples))
    })
    .await
    .context("ACE-Music compose task panicked")??;

    if want_music && !report.pcm_i16.is_empty() {
        report.write_wav(&output_path).with_context(|| {
            format!("failed to write WAV output to '{}'", output_path.display())
        })?;
        println!(
            "Wrote {:.2}s 48 kHz stereo WAV to {} ({} frames, {:.2}s elapsed)",
            report.duration_seconds(),
            output_path.display(),
            total_pcm_samples.max(report.pcm_i16.len() / 2),
            report.seconds_elapsed
        );
    } else {
        println!(
            "Completed LM planning/score ({} tokens) in {:.2}s",
            report.music_tokens.len(),
            report.seconds_elapsed
        );
    }
    Ok(())
}
