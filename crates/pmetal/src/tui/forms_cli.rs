//! A form's command line against the real parser, and its fields against its
//! spec's flags.
//!
//! Each test sets a form's fields to values that are not the defaults, takes
//! the command the form would launch, has `Cli::try_parse_from` read it, turns
//! what the parser read back into the spec, and compares that to the spec the
//! form built. A field the form drops, a flag the parser does not know, or a
//! value one side reads differently from the other shows up as a difference.

use pmetal_core::JobFields;
use pmetal_core::jobs::{
    BenchCorpusSpec, BenchGdnSpec, BenchGenSpec, BenchSpec, BenchWorkloadSpec, ClusterUpSpec,
    ComposeSpec, DecideSpec, DflashSpec, DistillSpec, EmbedTrainSpec, EvalSpec, FuseSpec, GrpoSpec,
    ImageSpec, ImatrixSpec, MergeSpec, PackExpertsSpec, PreferenceSpec, PretrainSpec, QuantizeSpec,
    RlkdSpec, ServeSpec, SpeakSpec, Spec, TokenizeSpec, TrainAsrSpec, TrainDiffusionSpec,
    TrainDraftSpec, TrainMtpSpec, TrainSpec, TrainTtsSpec, TranscribeSpec, UploadSpec, UpscaleSpec,
    VerifySpec, VideoSpec, VocodeSpec,
};
use serde_json::{Value, json};

use crate::cli::Commands;
use crate::tui::app::Forms;
use crate::tui::cli_check::assert_parses;
use crate::tui::tabs::{FormTab, Pick};

fn model(id: &str) -> Pick<'_> {
    Pick::Model {
        id,
        architecture: None,
    }
}

fn set(form: &mut impl FormTab, label: &str, value: &str) {
    form.panel_mut().form.set_value(label, value);
}

/// Every form with what it needs to start.
fn filled() -> Forms {
    let mut f = Forms::new();
    f.training.on_pick("Model", model("org/Base"));
    f.training.on_pick("Dataset", Pick::Dataset("data.jsonl"));
    f.distillation.on_pick("Teacher", model("big/Teacher"));
    f.distillation.on_pick("Student", model("small/Student"));
    f.distillation
        .on_pick("Dataset", Pick::Dataset("data.jsonl"));
    f.grpo.on_pick("Model", model("org/Base"));
    f.grpo.on_pick("Dataset", Pick::Dataset("prompts.jsonl"));
    f.rlkd.on_pick("Policy Model", model("org/Policy"));
    f.rlkd.on_pick("Teacher Model", model("big/Teacher"));
    f.rlkd.on_pick("Dataset", Pick::Dataset("data.jsonl"));
    f.preference.on_pick("Model", model("org/Base"));
    f.preference
        .on_pick("Dataset", Pick::Dataset("pairs.jsonl"));
    f.embed_train.on_pick("Model", model("org/Embedder"));
    f.embed_train
        .on_pick("Dataset", Pick::Dataset("pairs.jsonl"));
    set(&mut f.pretrain, "Architecture", "llama");
    set(&mut f.pretrain, "Shards (csv)", "a.bin,b.bin");
    f.train_mtp.on_pick("Target Model", model("org/Base"));
    set(&mut f.train_mtp, "Shards (csv)", "a.bin");
    f.train_draft.on_pick("Target Model", model("org/Target"));
    set(&mut f.train_draft, "Draft Config", "draft.json");
    set(&mut f.train_draft, "Shards (csv)", "a.bin");
    f.train_diffusion.on_pick("Model", model("org/Base"));
    f.train_diffusion
        .on_pick("Dataset", Pick::Dataset("data.jsonl"));
    f.train_tts
        .on_pick("Base Model", model("Qwen/Qwen3-TTS-Base"));
    f.train_tts
        .on_pick("Recordings", Pick::Dataset("lines.jsonl"));
    set(&mut f.train_tts, "Speaker Name", "ada");
    f.train_asr
        .on_pick("Transcription Model", model("Qwen/Qwen3-ASR"));
    f.train_asr
        .on_pick("Recordings", Pick::Dataset("lines.jsonl"));
    set(&mut f.tokenize, "Input JSONL", "in.jsonl");
    set(&mut f.tokenize, "Output Dir", "shards");
    f.tokenize.on_pick("Tokenizer Model", model("org/Base"));
    f.dflash.on_pick("Target Model", model("org/Target"));
    f.dflash.on_pick("Draft Model", model("org/Draft"));
    set(&mut f.dflash, "Prompt", "hello");
    f.decide.on_pick("Model", model("org/Clef"));
    set(&mut f.decide, "Request JSON", "req.json");
    f.serve.on_pick("Model", model("org/Base"));
    f.speak.on_pick("Speech Model", model("Qwen/Qwen3-TTS"));
    set(&mut f.speak, "Text", "Hello.");
    set(&mut f.speak, "Output WAV", "out.wav");
    f.transcribe
        .on_pick("Transcription Model", model("Qwen/Qwen3-ASR"));
    set(&mut f.transcribe, "Recording", "clip.wav");
    f.image
        .on_pick("Model", model("black-forest-labs/FLUX.1-schnell"));
    set(
        &mut f.image,
        "Prompt",
        "a stainless steel teapot in morning light",
    );
    set(&mut f.image, "Output Image", "out.png");
    f.upscale
        .on_pick("Model", model("kandinskylab/Kandinsky-ImageSR-2.0"));
    set(&mut f.upscale, "Input", "in.png");
    set(&mut f.upscale, "Output", "out.png");
    f.compose
        .on_pick("Model", model("ACE-Music/ACE-Music-V1-Flash"));
    set(&mut f.compose, "Caption", "upbeat synthwave");
    set(&mut f.compose, "Output WAV", "song.wav");
    f.video
        .on_pick("Model", model("Wan-AI/Wan2.2-TI2V-5B-Diffusers"));
    set(&mut f.video, "Prompt", "lanterns drifting over calm water");
    set(&mut f.video, "Output Video", "clip.mp4");
    f.vocode.on_pick("Vocoder", model("nvidia/bigvgan"));
    set(&mut f.vocode, "Input", "in.wav");
    set(&mut f.vocode, "Output WAV", "out.wav");
    f.fuse.on_pick("Base Model", model("org/Base"));
    set(&mut f.fuse, "LoRA Adapter", "adapter");
    set(&mut f.fuse, "Output Dir", "fused");
    f.quantize.on_pick("Model", model("org/Base"));
    f.imatrix.on_pick("Model", model("org/Base"));
    f.imatrix
        .on_pick("Calibration Data", Pick::Dataset("calib.txt"));
    f.pack_experts.on_pick("Model", model("org/MoE"));
    f.merge.on_pick("Model A", model("org/A"));
    f.merge.on_pick("Model B", model("org/B"));
    set(&mut f.merge, "Output Dir", "merged");
    f.eval.on_pick("Model", model("org/Base"));
    f.eval.on_pick("Dataset", Pick::Dataset("eval.jsonl"));
    f.verify.on_pick("Model", model("org/Base"));
    set(&mut f.upload, "Local Directory", "./output/adapter");
    set(&mut f.upload, "Target Repo", "org/my-adapter");
    set(&mut f.ollama, "Base Model", "/m.gguf");
    f
}

#[test]
fn every_form_launches_a_command_the_cli_parses() {
    let forms = filled();
    for (tab, form) in forms.each() {
        let plan = form
            .plan()
            .unwrap_or_else(|issues| panic!("{tab}: {issues:?}"));
        // A command this build was compiled without (the server needs
        // `--features serve`) cannot be parsed; the interface says so instead.
        if crate::tui::jobs::missing_command(&plan).is_some() {
            assert_eq!(
                plan.subcommand, "serve",
                "{tab} launches a command that is not in this build"
            );
            continue;
        }
        assert_parses(&plan);
    }
}

/// The flags a spec can spell that its form has no field for.
fn omitted<S: JobFields>() -> Vec<&'static str> {
    let in_form: Vec<&str> = S::field_descriptors()
        .iter()
        .filter_map(|d| d.argv)
        .collect();
    S::argv_flags()
        .iter()
        .copied()
        .filter(|flag| !in_form.contains(flag))
        .collect()
}

/// The flags that are off the forms on purpose: `(subcommand, flag, why)`. A
/// flag the spec has that is in neither the form nor this table is a control
/// the interface lacks: add the field, or the reason.
const LEFT_OFF: &[(&str, &str, &str)] = &[
    (
        "train",
        "--config",
        "a config file replaces the form's values, so it would make the form lie about the run",
    ),
    (
        "train",
        "--log-metrics",
        "the interface sets it to the run's output directory, where the Jobs tab reads it",
    ),
];

#[test]
fn every_spec_flag_is_on_the_form_or_left_off_for_a_stated_reason() {
    let mut surprises = Vec::new();
    let mut stale = Vec::new();
    macro_rules! check {
        ($spec:ty) => {
            let omitted = omitted::<$spec>();
            for flag in &omitted {
                if !LEFT_OFF
                    .iter()
                    .any(|(sub, f, _)| *sub == <$spec>::subcommand() && f == flag)
                {
                    surprises.push(format!("{} {flag}", <$spec>::subcommand()));
                }
            }
            for (sub, flag, _) in LEFT_OFF {
                if *sub == <$spec>::subcommand() && !omitted.contains(flag) {
                    stale.push(format!("{sub} {flag}"));
                }
            }
        };
    }
    check!(TrainSpec);
    check!(DistillSpec);
    check!(GrpoSpec);
    check!(RlkdSpec);
    check!(PreferenceSpec);
    check!(PretrainSpec);
    check!(EmbedTrainSpec);
    check!(TrainMtpSpec);
    check!(TrainDraftSpec);
    check!(TrainDiffusionSpec);
    check!(TrainTtsSpec);
    check!(TrainAsrSpec);
    check!(TokenizeSpec);
    check!(DflashSpec);
    check!(DecideSpec);
    check!(ServeSpec);
    check!(SpeakSpec);
    check!(TranscribeSpec);
    check!(ImageSpec);
    check!(UpscaleSpec);
    check!(ComposeSpec);
    check!(VideoSpec);
    check!(VocodeSpec);
    check!(FuseSpec);
    check!(QuantizeSpec);
    check!(ImatrixSpec);
    check!(PackExpertsSpec);
    check!(MergeSpec);
    check!(EvalSpec);
    check!(VerifySpec);
    check!(UploadSpec);
    check!(BenchSpec);
    check!(BenchWorkloadSpec);
    check!(BenchCorpusSpec);
    check!(BenchGenSpec);
    check!(BenchGdnSpec);
    check!(ClusterUpSpec);
    assert!(
        surprises.is_empty(),
        "flags with no field on their form and no stated reason: {surprises:?}"
    );
    assert!(
        stale.is_empty(),
        "reasons for flags that now have a field: {stale:?}"
    );
}

#[test]
fn a_spec_field_with_no_descriptor_would_be_found_by_the_flag_check() {
    // `--log-metrics` is a flag of RlkdSpec too; it is on the form (it has a
    // descriptor), unlike TrainSpec's, so the table need not name it.
    assert!(
        omitted::<RlkdSpec>().is_empty(),
        "{:?}",
        omitted::<RlkdSpec>()
    );
    assert_eq!(omitted::<TrainSpec>(), ["--config", "--log-metrics"]);
}

/// The spec the form built, as JSON, with the fields the interface sets itself
/// (where a run logs) taken from the parsed one.
fn form_spec<S: Spec>(form: &impl FormTab, parsed: &Value) -> Value {
    let mut spec =
        serde_json::to_value(form.panel().form.to_spec::<S>().expect("the form is valid")).unwrap();
    if let Some(log) = parsed.get("log_metrics") {
        spec["log_metrics"] = log.clone();
    }
    spec
}

fn json_of<S: serde::Serialize>(spec: S) -> Value {
    serde_json::to_value(spec).unwrap()
}

#[test]
fn what_the_cli_reads_from_each_form_is_the_spec_the_form_built() {
    let mut f = filled();

    // Training: numbers, a toggle, an option, an optional, a list.
    set(&mut f.training, "Epochs", "3");
    set(&mut f.training, "Learning Rate", "1e-5");
    set(&mut f.training, "Batch Size", "2");
    set(&mut f.training, "Quantization", "nf4");
    set(&mut f.training, "Cut Cross-Entropy", "Enabled");
    set(&mut f.training, "Resume", "Enabled");
    set(&mut f.training, "Eval Dataset", "eval.jsonl");
    let plan = f.training.plan().unwrap();
    let Commands::Train(args) = assert_parses(&plan) else {
        panic!("not a train command")
    };
    let parsed = json_of(TrainSpec::from(args));
    assert_eq!(parsed["epochs"], 3);
    assert_eq!(parsed["resume"], true);
    assert_eq!(form_spec::<TrainSpec>(&f.training, &parsed), parsed);

    // Distillation.
    set(&mut f.distillation, "Temperature", "3.5");
    set(&mut f.distillation, "Resume", "Enabled");
    let plan = f.distillation.plan().unwrap();
    let Commands::Distill(args) = assert_parses(&plan) else {
        panic!("not a distill command")
    };
    let parsed = json_of(DistillSpec::from(args));
    assert_eq!(parsed["resume"], true);
    assert_eq!(form_spec::<DistillSpec>(&f.distillation, &parsed), parsed);

    // GRPO: the fields the old hand-written mapping never read.
    set(&mut f.grpo, "Loss Type", "gspo");
    set(&mut f.grpo, "Updates per Batch", "2");
    set(&mut f.grpo, "Checkpoint Every", "10");
    set(&mut f.grpo, "Optimizer", "lion");
    set(&mut f.grpo, "Resume", "Enabled");
    let plan = f.grpo.plan().unwrap();
    let Commands::Grpo(args) = assert_parses(&plan) else {
        panic!("not a grpo command")
    };
    let parsed = json_of(GrpoSpec::from(args));
    assert_eq!(parsed["loss_type"], "gspo");
    assert_eq!(parsed["optimizer"], "lion");
    assert_eq!(form_spec::<GrpoSpec>(&f.grpo, &parsed), parsed);

    // RLKD and preference optimization.
    set(&mut f.rlkd, "Learning Rate", "2e-6");
    let plan = f.rlkd.plan().unwrap();
    let Commands::Rlkd(args) = assert_parses(&plan) else {
        panic!("not an rlkd command")
    };
    let parsed = json_of(RlkdSpec::from(args));
    assert_eq!(form_spec::<RlkdSpec>(&f.rlkd, &parsed), parsed);
    set(&mut f.preference, "Learning Rate", "5e-6");
    let plan = f.preference.plan().unwrap();
    let Commands::Preference(args) = assert_parses(&plan) else {
        panic!("not a preference command")
    };
    let parsed = json_of(PreferenceSpec::from(args));
    assert_eq!(form_spec::<PreferenceSpec>(&f.preference, &parsed), parsed);

    // Quantize, merge, eval, dflash, tokenize.
    set(&mut f.quantize, "Method", "dynamic");
    set(&mut f.quantize, "KL Calibration", "Enabled");
    set(&mut f.quantize, "Target BPW", "4.5");
    let plan = f.quantize.plan().unwrap();
    let Commands::Quantize(args) = assert_parses(&plan) else {
        panic!("not a quantize command")
    };
    let parsed = json_of(QuantizeSpec::from(args));
    assert_eq!(parsed["kl_calibrate"], true);
    assert_eq!(form_spec::<QuantizeSpec>(&f.quantize, &parsed), parsed);

    set(&mut f.merge, "Method", "slerp");
    set(&mut f.merge, "SLERP t", "0.25");
    let plan = f.merge.plan().unwrap();
    let Commands::Merge(args) = assert_parses(&plan) else {
        panic!("not a merge command")
    };
    let parsed = json_of(MergeSpec::from(args));
    assert_eq!(form_spec::<MergeSpec>(&f.merge, &parsed), parsed);

    set(&mut f.eval, "Num Samples", "50");
    set(&mut f.eval, "JSON Output", "Enabled");
    let plan = f.eval.plan().unwrap();
    let Commands::Eval(args) = assert_parses(&plan) else {
        panic!("not an eval command")
    };
    let parsed = json_of(EvalSpec::from(args));
    assert_eq!(parsed["json"], true);
    assert_eq!(form_spec::<EvalSpec>(&f.eval, &parsed), parsed);

    set(&mut f.dflash, "Max New Tokens", "64");
    set(&mut f.dflash, "Draft FP8", "Enabled");
    let plan = f.dflash.plan().unwrap();
    let Commands::Dflash(args) = assert_parses(&plan) else {
        panic!("not a dflash command")
    };
    let parsed = json_of(DflashSpec::from(args));
    assert_eq!(form_spec::<DflashSpec>(&f.dflash, &parsed), parsed);

    set(&mut f.tokenize, "Docs Per Shard", "500");
    let plan = f.tokenize.plan().unwrap();
    let Commands::Tokenize(args) = assert_parses(&plan) else {
        panic!("not a tokenize command")
    };
    let parsed = json_of(TokenizeSpec::from(args));
    assert_eq!(form_spec::<TokenizeSpec>(&f.tokenize, &parsed), parsed);

    set(&mut f.upscale, "Upscale Factor", "2");
    set(&mut f.upscale, "Recursive Passes", "3");
    set(&mut f.upscale, "Quantization", "mxfp4");
    set(&mut f.upscale, "Color Fix", "wavelet");
    set(&mut f.upscale, "Staged Execution", "Enabled");
    set(&mut f.upscale, "Profile Stages", "Enabled");
    set(&mut f.upscale, "Video Codec", "hevc_videotoolbox");
    set(&mut f.upscale, "Video CRF", "20");
    set(&mut f.upscale, "Output FPS", "24");
    set(&mut f.upscale, "Max Frames", "120");
    set(&mut f.upscale, "Strip Audio", "Enabled");
    let plan = f.upscale.plan().unwrap();
    let Commands::Upscale(args) = assert_parses(&plan) else {
        panic!("not an upscale command")
    };
    let parsed = json_of(UpscaleSpec::from(args));
    assert_eq!(parsed["upscale_factor"], 2);
    assert_eq!(parsed["quant"], "mxfp4");
    assert_eq!(parsed["color_fix"], "wavelet");
    assert_eq!(form_spec::<UpscaleSpec>(&f.upscale, &parsed), parsed);

    set(&mut f.compose, "Duration", "30");
    set(&mut f.compose, "BPM", "124");
    set(&mut f.compose, "Precision", "8bit");
    set(&mut f.compose, "DiT Sampler", "ab3");
    set(&mut f.compose, "DiT Steps", "15");
    set(&mut f.compose, "Staged Execution", "Enabled");
    let plan = f.compose.plan().unwrap();
    let Commands::Compose(args) = assert_parses(&plan) else {
        panic!("not a compose command")
    };
    let parsed = json_of(ComposeSpec::from(args));
    assert_eq!(parsed["precision"], "8bit");
    assert_eq!(parsed["sampler"], "ab3");
    assert_eq!(parsed["staged"], true);
    assert_eq!(form_spec::<ComposeSpec>(&f.compose, &parsed), parsed);

    set(&mut f.video, "Width", "640");
    set(&mut f.video, "Height", "384");
    set(&mut f.video, "Frames", "17");
    set(&mut f.video, "Precision", "q8");
    set(&mut f.video, "Scheduler", "euler");
    let plan = f.video.plan().unwrap();
    let Commands::Video(args) = assert_parses(&plan) else {
        panic!("not a video command")
    };
    let parsed = json_of(VideoSpec::from(args));
    assert_eq!(parsed["width"], 640);
    assert_eq!(parsed["precision"], "q8");
    assert_eq!(parsed["scheduler"], "euler");
    assert_eq!(form_spec::<VideoSpec>(&f.video, &parsed), parsed);

    // Remaining specs: imatrix, fuse, pack_experts, decide, speak, transcribe, vocode,
    // and trainer-gated embed_train, pretrain, train_mtp, train_draft, train_diffusion, train_tts, train_asr.
    set(&mut f.imatrix, "Context Size", "256");
    set(&mut f.imatrix, "Chunks", "20");
    let Commands::Imatrix(args) = assert_parses(&f.imatrix.plan().unwrap()) else {
        panic!("not an imatrix command")
    };
    let parsed = json_of(ImatrixSpec::from(args));
    assert_eq!(parsed["ctx_size"], 256);
    assert_eq!(form_spec::<ImatrixSpec>(&f.imatrix, &parsed), parsed);

    set(&mut f.fuse, "Override Rank", "8");
    set(&mut f.fuse, "Low-Memory", "Enabled");
    let Commands::Fuse(args) = assert_parses(&f.fuse.plan().unwrap()) else {
        panic!("not a fuse command")
    };
    let parsed = json_of(FuseSpec::from(args));
    assert_eq!(parsed["low_memory"], true);
    assert_eq!(form_spec::<FuseSpec>(&f.fuse, &parsed), parsed);

    set(&mut f.pack_experts, "Bits", "2");
    let Commands::PackExperts(args) = assert_parses(&f.pack_experts.plan().unwrap()) else {
        panic!("not a pack-experts command")
    };
    let parsed = json_of(PackExpertsSpec::from(args));
    assert_eq!(parsed["bits"], 2);
    assert_eq!(
        form_spec::<PackExpertsSpec>(&f.pack_experts, &parsed),
        parsed
    );

    set(&mut f.decide, "Max Prompt Tokens", "1024");
    set(&mut f.decide, "Compact Output", "Enabled");
    let Commands::Decide(args) = assert_parses(&f.decide.plan().unwrap()) else {
        panic!("not a decide command")
    };
    let parsed = json_of(DecideSpec::from(args));
    assert_eq!(parsed["compact"], true);
    assert_eq!(form_spec::<DecideSpec>(&f.decide, &parsed), parsed);

    set(&mut f.speak, "Max Frames", "32");
    set(&mut f.speak, "Seed", "7");
    let Commands::Speak(args) = assert_parses(&f.speak.plan().unwrap()) else {
        panic!("not a speak command")
    };
    let parsed = json_of(SpeakSpec::from(args));
    assert_eq!(parsed["seed"], 7);
    assert_eq!(form_spec::<SpeakSpec>(&f.speak, &parsed), parsed);

    set(&mut f.transcribe, "Format", "json");
    let Commands::Transcribe(args) = assert_parses(&f.transcribe.plan().unwrap()) else {
        panic!("not a transcribe command")
    };
    let parsed = json_of(TranscribeSpec::from(args));
    assert_eq!(parsed["format"], "json");
    assert_eq!(form_spec::<TranscribeSpec>(&f.transcribe, &parsed), parsed);

    set(&mut f.vocode, "Chunk Frames", "16");
    let Commands::Vocode(args) = assert_parses(&f.vocode.plan().unwrap()) else {
        panic!("not a vocode command")
    };
    let parsed = json_of(VocodeSpec::from(args));
    assert_eq!(parsed["chunk_frames"], 16);
    assert_eq!(form_spec::<VocodeSpec>(&f.vocode, &parsed), parsed);

    #[cfg(feature = "trainer")]
    {
        set(&mut f.embed_train, "Loss", "triplet");
        set(&mut f.embed_train, "Disable L2 Norm", "Enabled");
        let Commands::EmbedTrain(args) = assert_parses(&f.embed_train.plan().unwrap()) else {
            panic!("not an embed-train command")
        };
        let parsed = json_of(EmbedTrainSpec::from(args));
        assert_eq!(parsed["no_normalize"], true);
        assert_eq!(form_spec::<EmbedTrainSpec>(&f.embed_train, &parsed), parsed);

        set(&mut f.pretrain, "Seq Len", "1024");
        set(&mut f.pretrain, "Document Mask", "Enabled");
        let Commands::Pretrain(args) = assert_parses(&f.pretrain.plan().unwrap()) else {
            panic!("not a pretrain command")
        };
        let parsed = json_of(PretrainSpec::from(args));
        assert_eq!(parsed["document_mask"], true);
        assert_eq!(form_spec::<PretrainSpec>(&f.pretrain, &parsed), parsed);

        set(&mut f.train_mtp, "Qwen MTP Layers", "2");
        let Commands::TrainMtp(args) = assert_parses(&f.train_mtp.plan().unwrap()) else {
            panic!("not a train-mtp command")
        };
        let parsed = json_of(TrainMtpSpec::from(args));
        assert_eq!(parsed["mtp_layers"], 2);
        assert_eq!(form_spec::<TrainMtpSpec>(&f.train_mtp, &parsed), parsed);

        set(&mut f.train_draft, "Steps", "50");
        let Commands::TrainDraft(args) = assert_parses(&f.train_draft.plan().unwrap()) else {
            panic!("not a train-draft command")
        };
        let parsed = json_of(TrainDraftSpec::from(args));
        assert_eq!(parsed["steps"], 50);
        assert_eq!(form_spec::<TrainDraftSpec>(&f.train_draft, &parsed), parsed);

        set(&mut f.train_diffusion, "Corrupted Only", "Disabled");
        set(&mut f.train_diffusion, "Steps", "25");
        let Commands::TrainDiffusion(args) = assert_parses(&f.train_diffusion.plan().unwrap())
        else {
            panic!("not a train-diffusion command")
        };
        let parsed = json_of(TrainDiffusionSpec::from(args));
        assert_eq!(parsed["corrupted_only"], false);
        assert_eq!(
            form_spec::<TrainDiffusionSpec>(&f.train_diffusion, &parsed),
            parsed
        );

        set(&mut f.train_tts, "Epochs", "4");
        let Commands::TrainTts(args) = assert_parses(&f.train_tts.plan().unwrap()) else {
            panic!("not a train-tts command")
        };
        let parsed = json_of(TrainTtsSpec::from(args));
        assert_eq!(parsed["epochs"], 4);
        assert_eq!(form_spec::<TrainTtsSpec>(&f.train_tts, &parsed), parsed);

        f.train_asr
            .on_pick("Held-out Recordings", Pick::Dataset("eval.jsonl"));
        set(&mut f.train_asr, "Patience", "3");
        let Commands::TrainAsr(args) = assert_parses(&f.train_asr.plan().unwrap()) else {
            panic!("not a train-asr command")
        };
        let parsed = json_of(TrainAsrSpec::from(args));
        assert_eq!(parsed["patience"], 3);
        assert_eq!(form_spec::<TrainAsrSpec>(&f.train_asr, &parsed), parsed);
    }
}

#[test]
fn a_benchmark_form_reads_back_for_basic_and_workload() {
    let mut f = filled();
    set(&mut f.bench, "Batch Size", "2");
    set(&mut f.bench, "Seq Len", "256");
    let plan = f.bench.plan().unwrap();
    let Commands::Bench(args) = assert_parses(&plan) else {
        panic!("not a bench command")
    };
    let parsed = json_of(BenchSpec::from(args));
    assert_eq!(
        parsed,
        json!({"model": "Qwen/Qwen3-0.6B", "batch_size": 2, "seq_len": 256})
    );
    assert_eq!(form_spec::<BenchSpec>(&f.bench, &parsed), parsed);

    set(&mut f.bench_workload, "Prompt Samples", "4");
    set(&mut f.bench_workload, "Decode Steps", "16");
    let Commands::BenchWorkload {
        prompt_samples,
        decode_steps,
        preset,
        ..
    } = assert_parses(&f.bench_workload.plan().unwrap())
    else {
        panic!("not a bench-workload command")
    };
    assert_eq!((prompt_samples, decode_steps), (4, 16));
    assert!(preset.is_none());
}

#[cfg(feature = "serve")]
#[test]
fn a_serve_form_reads_back() {
    let mut f = filled();
    set(&mut f.serve, "Port", "9090");
    set(&mut f.serve, "FP8 Weights", "Enabled");
    set(&mut f.serve, "CORS Origins", "http://localhost:3000");
    let plan = f.serve.plan().unwrap();
    let Commands::Serve(args) = assert_parses(&plan) else {
        panic!("not a serve command")
    };
    let (spec, keys) = args.into_spec();
    assert!(keys.is_empty());
    assert_eq!(spec.port, 9090);
    assert!(spec.fp8);
    let parsed = json_of(spec);
    assert_eq!(form_spec::<ServeSpec>(&f.serve, &parsed), parsed);
}
