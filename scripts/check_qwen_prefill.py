"""Compare greedy Qwen3.5 TTFT on one local snapshot with MLX-LM or another PMetal build."""

import argparse
import gzip
import hashlib
import os
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

import perf_receipt as perf
from transformers import AutoTokenizer


def compare(model, args):
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    header = "Reply with the word apple. Context:"

    def length(prompt):
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )
        return len(getattr(tokens, "input_ids", tokens))

    os.environ["MODEL"] = str(model)
    trace = shlex.quote(str(Path(__file__).with_name("mlx_lm_trace.py")))
    a = (
        f'{shlex.quote(sys.executable)} {trace} --model "$MODEL" --prompt "$PROMPT" '
        "--max-tokens 8 --extra-stop-id 248044"
    )

    def executable(name):
        path = shutil.which(name)
        if not path:
            raise ValueError(f"cannot find executable {name}")
        return Path(path).resolve()

    def command(binary):
        return (
            f'{shlex.quote(str(binary))} infer --model "$MODEL" --prompt "$PROMPT" '
            "--max-tokens 8 --json --no-thinking --temperature 0 --top-k 0 --top-p 1 "
            "--min-p 0 --repetition-penalty 1 --frequency-penalty 0 --presence-penalty 0"
        )

    binaries = {"B": executable(args.pmetal)}
    b = command(binaries["B"])
    if args.baseline_pmetal:
        binaries["A"] = executable(args.baseline_pmetal)
        a = command(binaries["A"])

    def binary_hashes():
        return {side: hashlib.sha256(path.read_bytes()).hexdigest()
                for side, path in binaries.items()}

    ok = True
    for n in args.lengths:
        prompt = header + " blue" * (n - length(header))
        if length(prompt) != n:
            raise ValueError(f"cannot create a {n}-token prompt for this tokenizer")
        os.environ["PROMPT"] = prompt
        hardware = perf.detect_hardware_info()
        hardware["pmetal_sha256"] = binary_hashes()
        hardware["prefill_env"] = {
            k: os.environ[k] for k in ("PMETAL_PACKED_GDN", "PMETAL_REUSE_PREFILL_CACHE",
                                       "PMETAL_QWEN_PREFILL_CHUNK", "PMETAL_CACHE_LIMIT_MB")
            if k in os.environ
        }
        hardware["before"] = perf.host_state()
        trials = perf.collect(a, b, 6, model, sample_load=True)
        hardware["after"] = perf.host_state()
        if binary_hashes() != hardware["pmetal_sha256"]:
            raise ValueError("PMetal executable changed during collection")
        if any(t["trace"]["prompt_tokens"] != n for t in trials):
            raise ValueError(f"expected exactly {n} prompt tokens")
        receipt = perf.score_trials(
            f"qwen35-prefill-{n}", trials, 1.0, hardware=hardware
        )
        path = args.out / f"qwen35-prefill-{n}.json.gz"
        with gzip.GzipFile(path, "wb", mtime=0) as output:
            output.write(perf.canonical_json_bytes(receipt))
        print(path, receipt["comparison"], flush=True)
        ok &= perf.qualifies(receipt)
    return 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument(
        "--stage-in", type=Path, help="Copy into a temporary directory on this volume"
    )
    parser.add_argument("--pmetal", default="pmetal")
    parser.add_argument("--baseline-pmetal", help="Use this executable as A instead of MLX-LM")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[512, 4096, 16384])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.stage_in:
        return compare(args.model, args)
    with tempfile.TemporaryDirectory(dir=args.stage_in, prefix="pm-check-") as scratch:
        model = Path(scratch) / args.model.resolve().name
        shutil.copytree(args.model, model, copy_function=shutil.copyfile)
        if perf.snapshot_identity(model) != perf.snapshot_identity(args.model):
            raise ValueError("staged snapshot differs from source")
        return compare(model, args)


if __name__ == "__main__":
    raise SystemExit(main())
