//! Run the real PMetal CLI against a local substitute for the optional worker.
//! Neither the network nor model weights are required.
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::process::Command;

#[test]
fn speech_worker_contract() {
    let dir = tempfile::tempdir().unwrap();
    let worker = dir.path().join("speech worker");
    fs::write(
        &worker,
        r#"#!/bin/sh
set -eu
test -z "${HF_TOKEN:-}"
case "$1" in
    speak)
        test "$2" = "--tts=local Kokoro"
        test "$3" = "--output=audio/speech.wav"
        test "$5" = "--voice=af_heart"
        test "$6" = "--speed=1.1"
        test "$(cat)" = "--not-a-flag"
        cp input.wav audio/speech.wav
        echo '{"output":"audio/speech.wav","sample_rate":16000,"seconds":1}'
        ;;
    transcribe)
        test "$2" = "--stt=local Cohere"
        test "$4" = "--language=en"
        test "$5" = "--clean"
        test "$6" = "--timestamps"
        test -s "$7"
        echo '{"text":"Hello.","words":[{"text":"Hello","start":0.1,"end":0.8}]}'
        ;;
    *) exit 9 ;;
esac
"#,
    )
    .unwrap();
    fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
    fs::write(
        dir.path().join("input.wav"),
        pmetal_vocoder::audio::write_wav_pcm16(&[0; 16000], 16000),
    )
    .unwrap();
    let launch = |args: &[&str]| {
        let result = Command::new(env!("CARGO_BIN_EXE_pmetal"))
            .current_dir(dir.path())
            .env("PMETAL_EPICHORD_BIN", &worker)
            .env("HF_TOKEN", "test-only")
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    };
    launch(&[
        "speak",
        "--epichord",
        "--model",
        "local Kokoro",
        "--text=--not-a-flag",
        "--voice",
        "af_heart",
        "--speed",
        "1.1",
        "--output",
        "audio/speech.wav",
    ]);
    launch(&[
        "transcribe",
        "--epichord",
        "--model",
        "local Cohere",
        "--input",
        "audio/speech.wav",
        "--language",
        "en",
        "--mode",
        "clean",
        "--format",
        "json",
        "--output",
        "words.json",
    ]);
    let result: serde_json::Value =
        serde_json::from_slice(&fs::read(dir.path().join("words.json")).unwrap()).unwrap();
    assert_eq!(result["text"], "Hello.");
    assert_eq!(result["duration"], 1.0);
    assert_eq!(result["language"], "en");
    assert_eq!(
        result["words"][0],
        serde_json::json!({"word":"Hello", "start":0.1, "end":0.8})
    );
}
