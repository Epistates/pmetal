# CPU tokenization

Choose a JSON integer from 1 through 16 in `threads.json`. Compare the same build, machine and power settings. Use a quiet Apple Silicon host. No model weights are involved.

Build the reference binary from revision `4cd86040f40135af7e0ce6c5ec36c1a16f302cc7` in a separate checkout with `cargo build --locked --release -p pmetal --bin pmetal --no-default-features --features cli`. Put its target/release directory first on PATH. From this repository root, run

```sh
pmetal --version
python3 -I -B scripts/check_tokenize.py
python3 -I -B scripts/check_tokenize.py --replay 4
```

The first scoring command and `aptllm --challenge tokenize baseline` read the selected thread count. Replay takes an explicit count and prints the full receipt. Record the executable hash and hardware alongside each score. Keep local machine details private.

Two ABBA blocks compare one thread with the candidate on 4,096 generated documents. Each output must match the expected lengths and token IDs. Higher median speedup wins. Confirm gains in independent runs with identical binary hashes. The CI check builds the current revision and gates parity only. Shared runner timings are diagnostic. Changes to the receipt helper require a review of its pinned digest in the evaluator.
