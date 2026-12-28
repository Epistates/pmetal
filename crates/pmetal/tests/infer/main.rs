//! `pmetal infer` on a tiny model, on both engines a checkpoint can run on:
//! the native engine its architecture selects (Qwen3's here), and the shared
//! model, chosen with `PMETAL_DISABLE_NATIVE_BRIDGE` as a person comparing the
//! two would. Each run starts the real binary.

use crate::tiny_model;

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use pmetal::data::infer_stream::InferStream;
use pmetal::inference_runner::{InferenceRunner, InferenceRunnerConfig};
use pmetal::models::StopReason;
use serde_json::Value;
use tempfile::TempDir;

/// The engines a checkpoint can run on.
#[derive(Clone, Copy, Debug)]
enum Engine {
    Native,
    Shared,
}

impl Engine {
    /// What the run logs when it picks this engine.
    fn log_line(self) -> &'static str {
        match self {
            Self::Native => "engine=Native",
            Self::Shared => "engine=Shared",
        }
    }
}

/// The tiny model, in a fresh directory.
fn workspace() -> (TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model");
    tiny_model::write_tiny_model(&model, 1);
    (dir, model)
}

/// `pmetal infer --model <model> <args>` on `engine`, to start.
fn infer_command(model: &Path, engine: Engine, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_pmetal"));
    command
        .arg("infer")
        .arg("--model")
        .arg(model)
        .args(args)
        .env("RUST_LOG", "info");
    match engine {
        Engine::Native => command.env_remove("PMETAL_DISABLE_NATIVE_BRIDGE"),
        Engine::Shared => command.env("PMETAL_DISABLE_NATIVE_BRIDGE", "1"),
    };
    command
}

/// `pmetal infer --model <model> <args>` on `engine`.
fn infer(model: &Path, engine: Engine, args: &[&str]) -> Output {
    infer_command(model, engine, args)
        .output()
        .expect("start the pmetal binary")
}

/// A successful run's standard output and error, or a failure showing both.
fn succeeded(engine: Engine, output: &Output) -> (String, String) {
    let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        output.status.success(),
        "{engine:?} engine: {}\n{stdout}\n{stderr}",
        output.status
    );
    assert!(
        stderr.contains(engine.log_line()),
        "the run did not use the {engine:?} engine:\n{stderr}"
    );
    (stdout, stderr)
}

/// The `name=value` figures of a benchmark line, such as
/// `Averages: prompt_tps=812.441, generation_tps=95.120, peak_memory=0.012`.
fn figures(line: &str) -> Vec<(&str, f64)> {
    let (_, figures) = line.split_once(": ").unwrap_or(("", line));
    figures
        .split(", ")
        .map(|pair| {
            let (name, value) = pair.split_once('=').unwrap();
            (name, value.trim().parse().unwrap())
        })
        .collect()
}

#[test]
fn benchmark_times_the_model_on_either_engine() {
    let (_dir, model) = workspace();
    // Real templates often require a first message even for synthetic workloads.
    std::fs::write(
        model.join("chat_template.jinja"),
        "{{ messages[0]['role'] }}",
    )
    .unwrap();
    for engine in [Engine::Native, Engine::Shared] {
        let output = infer(
            &model,
            engine,
            &[
                "--benchmark",
                "--benchmark-prompt-tokens",
                "16",
                "--max-tokens",
                "8",
                "--benchmark-iters",
                "2",
            ],
        );
        let (stdout, stderr) = succeeded(engine, &output);
        assert!(
            !stderr.contains("Jinja chat template render failed"),
            "{stderr}"
        );
        let trials = stdout.lines().filter(|l| l.starts_with("Trial ")).count();
        assert_eq!(trials, 2, "{engine:?} engine:\n{stdout}");
        let averages = stdout
            .lines()
            .find(|l| l.starts_with("Averages: "))
            .unwrap_or_else(|| panic!("{engine:?} engine printed no averages:\n{stdout}"));
        let figures = figures(averages);
        let names: Vec<&str> = figures.iter().map(|(name, _)| *name).collect();
        assert_eq!(names, ["prompt_tps", "generation_tps", "peak_memory"]);
        // The rates; the peak memory, in GB to three places, rounds to 0
        // on a model this small.
        for (name, value) in &figures[..2] {
            assert!(*value > 0.0, "{engine:?} engine: {name} is {value}");
        }
    }
}

#[test]
fn benchmark_refuses_what_it_cannot_time_before_the_model_loads() {
    let (_dir, model) = workspace();
    let draft = model.to_str().unwrap();
    let timed = ["--benchmark", "--benchmark-prompt-tokens", "16"];
    let cases: [(Vec<&str>, &str); 5] = [
        (vec!["--benchmark"], "--benchmark-prompt-tokens"),
        ([&timed[..], &["--ane"]].concat(), "--ane"),
        ([&timed[..], &["--mtp"]].concat(), "--mtp"),
        (
            [&timed[..], &["--draft-model", draft]].concat(),
            "--draft-model",
        ),
        (
            [&timed[..], &["--profile-layers"]].concat(),
            "--profile-layers",
        ),
    ];
    for (args, names) in cases {
        let output = infer(&model, Engine::Shared, &args);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success(), "{args:?} ran:\n{stderr}");
        assert!(
            stderr.contains(names),
            "{args:?} failed without naming {names}:\n{stderr}"
        );
        // The shared model loads in the runner's preparation.
        assert!(
            !stderr.contains("Loading dynamic model"),
            "{args:?} loaded the model before refusing:\n{stderr}"
        );
    }
}

#[test]
fn the_model_load_is_reported_apart_from_the_time_to_the_first_token() {
    let (_dir, model) = workspace();
    let ask = [
        "--prompt",
        "the cat",
        "--max-tokens",
        "6",
        "--temperature",
        "0",
    ];
    for engine in [Engine::Native, Engine::Shared] {
        // The JSON object has the load as its own figure.
        let output = infer(&model, engine, &[&ask[..], &["--json"]].concat());
        let (stdout, stderr) = succeeded(engine, &output);
        let report: Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{engine:?} engine: {e}:\n{stdout}\n{stderr}"));
        let load = report["model_load_seconds"].as_f64();
        assert!(
            load.is_some_and(|load| load > 0.0),
            "{engine:?} engine: model_load_seconds is {}",
            report["model_load_seconds"]
        );
        assert!(
            report["time_to_first_token_seconds"].as_f64().is_some(),
            "{engine:?} engine: {report}"
        );

        // The footer gives it on its own line, and its readers still find
        // the time to the first token.
        let output = infer(&model, engine, &ask);
        let (stdout, _) = succeeded(engine, &output);
        let mut stream = InferStream::new();
        stream.push(&stdout);
        let stats = stream.finish();
        assert!(stream.is_complete(), "{engine:?} engine:\n{stdout}");
        assert!(stats.tokens > 0, "{engine:?} engine:\n{stdout}");
        assert!(
            stats.first_token_seconds.is_some(),
            "{engine:?} engine:\n{stdout}"
        );
        assert!(
            stdout.lines().any(|l| l.starts_with("Model load: ")),
            "{engine:?} engine:\n{stdout}"
        );
        assert!(
            !stdout.contains("model load included"),
            "{engine:?} engine:\n{stdout}"
        );
    }
}

/// The native engines retain their loaded weights inside `prepare()`, so the
/// runner reports the load time and generation incurs zero reload overhead.
#[test]
fn the_native_engine_reports_the_load_it_does_while_generating() {
    let (_dir, model) = workspace();
    let mut runner = InferenceRunner::prepare(InferenceRunnerConfig {
        model_path: model,
        prompt: "the cat".into(),
        temperature: Some(0.0),
        max_tokens: Some(4),
        ..Default::default()
    })
    .expect("prepare");
    assert!(runner.state.is_native_only());
    let output = runner.state.generate_streaming(|_| true).expect("generate");
    assert_eq!(output.load_time, Duration::ZERO);
    assert!(runner.load_time() > Duration::ZERO);
}

/// A stop token ends the reply without being part of it, on either engine:
/// the run counts the tokens it showed and says the stop token ended it,
/// also when the stop token comes in the last slot the length allows.
#[test]
fn a_stop_token_ends_the_reply_without_being_counted() {
    let report = |model: &Path, engine: Engine, max_tokens: usize| -> Value {
        let max_tokens = max_tokens.to_string();
        // Sampled, with a seed whose first eight tokens are eight characters
        // (",,bymtka"): the tiny model's greedy reply is one character over
        // and over, and some draws are `<unk>`, which shows as nothing. The
        // draws come from MLX's random generator: if an MLX upgrade changes
        // them so that the reply no longer fits, the checks on the reply
        // below fail and show it.
        let ask = [
            "--prompt",
            "the cat",
            "--temperature",
            "1",
            "--seed",
            "2",
            "--json",
        ];
        let output = infer(
            model,
            engine,
            &[&ask[..], &["--max-tokens", &max_tokens]].concat(),
        );
        let (stdout, stderr) = succeeded(engine, &output);
        serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{engine:?} engine: {e}:\n{stdout}\n{stderr}"))
    };
    for engine in [Engine::Shared, Engine::Native] {
        let (_dir, model) = workspace();
        // The tiny model's reply, one character per token.
        let reply = report(&model, engine, 8);
        assert_eq!(reply["stopped_by"], "length", "{engine:?} engine: {reply}");
        let text: Vec<char> = reply["text"].as_str().unwrap().chars().collect();
        assert_eq!(
            reply["generated_tokens"],
            text.len(),
            "{engine:?} engine: {reply}"
        );
        // The token of its first character that is not also an earlier one
        // becomes a stop token, so the reply ends before that character.
        let at = (1..text.len())
            .find(|&i| !text[..i].contains(&text[i]))
            .unwrap_or_else(|| panic!("{engine:?} engine: no new character in {text:?}"));
        let path = model.join("generation_config.json");
        let mut config: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        config["eos_token_id"] = serde_json::json!([1, tiny_model::vocab()[&text[at].to_string()]]);
        std::fs::write(&path, config.to_string()).unwrap();
        let shown: String = text[..at].iter().collect();
        // With room for more tokens, and with the stop token in the last slot.
        for max_tokens in [8, at + 1] {
            let stopped = report(&model, engine, max_tokens);
            let context = format!("{engine:?} engine, --max-tokens {max_tokens}: {stopped}");
            assert_eq!(stopped["text"], shown.as_str(), "{context}");
            assert_eq!(stopped["generated_tokens"], at, "{context}");
            assert_eq!(stopped["stopped_by"], "eos", "{context}");
        }
    }
}

/// Ctrl-C ends a run after the token in flight, on either engine, and the
/// footer says the run was interrupted, as `--json`'s `stopped_by` does.
#[test]
fn ctrl_c_is_reported_as_an_interruption() {
    let (dir, model) = workspace();
    for engine in [Engine::Shared, Engine::Native] {
        let stdout = dir.path().join(format!("{engine:?}.stdout"));
        let ask = ["--prompt", "the cat", "--temperature", "0"];
        let mut child = infer_command(
            &model,
            engine,
            &[&ask[..], &["--max-tokens", "1000000"]].concat(),
        )
        .stdin(Stdio::null())
        .stdout(std::fs::File::create(&stdout).unwrap())
        .stderr(Stdio::null())
        .spawn()
        .expect("start the pmetal binary");
        let printed = || std::fs::read_to_string(&stdout).unwrap_or_default();
        // Text after the banner's last line means generation, and its Ctrl-C
        // handling, has started.
        let streaming = |out: &str| {
            ["Generating...\n", "Loading model...\n"]
                .iter()
                .find_map(|banner| out.split_once(banner))
                .is_some_and(|(_, text)| text.len() >= 4)
        };
        let started = Instant::now();
        while !streaming(&printed()) {
            assert!(
                child.try_wait().unwrap().is_none(),
                "{engine:?} engine ended before it streamed:\n{}",
                printed()
            );
            assert!(
                started.elapsed() < Duration::from_secs(120),
                "{engine:?} engine streamed nothing:\n{}",
                printed()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        let sent = Command::new("kill")
            .args(["-INT", &child.id().to_string()])
            .status()
            .unwrap();
        assert!(sent.success());
        let status = child.wait().unwrap();
        let out = printed();
        assert_eq!(status.code(), Some(130), "{engine:?} engine:\n{out}");
        assert!(
            out.lines().any(|line| line == "Stopped by: interruption"),
            "{engine:?} engine:\n{out}"
        );
    }
}

/// A run its caller stops is the caller's stop on the native engine, as on
/// the shared model: neither a stop token nor the length, also when the
/// caller stops on the last token the length allows.
#[test]
fn the_native_engine_reports_a_stop_by_its_caller() {
    let (_dir, model) = workspace();
    for max_tokens in [8, 3] {
        let mut runner = InferenceRunner::prepare(InferenceRunnerConfig {
            model_path: model.clone(),
            prompt: "the cat".into(),
            temperature: Some(0.0),
            max_tokens: Some(max_tokens),
            ..Default::default()
        })
        .expect("prepare");
        assert!(runner.state.is_native_only());
        let mut seen = 0;
        let output = runner
            .state
            .generate_streaming(|_| {
                seen += 1;
                seen < 3
            })
            .expect("generate");
        assert_eq!(output.num_generated, 3, "--max-tokens {max_tokens}");
        assert_eq!(
            output.stop_reason,
            StopReason::Interrupted,
            "--max-tokens {max_tokens}"
        );
    }
}

/// `--detect-repetition` stops a run that goes round a loop, on either
/// engine, and says so in `--json` and the footer; the token that closed the
/// loop, which the guard kept from the reply, is not counted.
#[test]
fn a_repetition_stop_is_reported_and_counts_what_was_shown() {
    // The tiny model's greedy reply is one character over and over: the
    // guard refuses the 32nd, which closes four rounds of the same 8.
    let (_dir, model) = workspace();
    let ask = [
        "--prompt",
        "the cat",
        "--temperature",
        "0",
        "--max-tokens",
        "200",
        "--detect-repetition",
    ];
    for engine in [Engine::Shared, Engine::Native] {
        let output = infer(&model, engine, &[&ask[..], &["--json"]].concat());
        let (stdout, stderr) = succeeded(engine, &output);
        let report: Value = serde_json::from_str(&stdout)
            .unwrap_or_else(|e| panic!("{engine:?} engine: {e}:\n{stdout}\n{stderr}"));
        assert_eq!(
            report["stopped_by"], "repetition",
            "{engine:?} engine: {report}"
        );
        let shown = report["text"].as_str().unwrap().chars().count();
        assert_eq!(shown, 31, "{engine:?} engine: {report}");
        assert_eq!(
            report["generated_tokens"], shown,
            "{engine:?} engine: {report}"
        );

        let output = infer(&model, engine, &ask);
        let (stdout, _) = succeeded(engine, &output);
        assert!(
            stdout
                .lines()
                .any(|line| line == "Stopped by: repetition loop"),
            "{engine:?} engine:\n{stdout}"
        );
    }
}

#[test]
fn requested_isq_quantizes_a_model_that_would_otherwise_run_natively() {
    let (_dir, model) = workspace();
    let mut runner = InferenceRunner::prepare(InferenceRunnerConfig {
        model_path: model,
        prompt: "the cat".into(),
        temperature: Some(0.0),
        max_tokens: Some(4),
        isq: pmetal::models::isq::IsqMode::Q4,
        ..Default::default()
    })
    .expect("prepare");
    let report = runner.isq_report.expect("applied ISQ");
    assert!(report.quantized_layers > 0, "{report:?}");
    assert!(report.bytes_after < report.bytes_before, "{report:?}");
    assert!(!runner.state.is_native_only());
    runner.state.generate_streaming(|_| true).expect("generate");
}
