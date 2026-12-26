#!/usr/bin/env bash
# Exercise local hybrid checkpoints without downloading or publishing weights.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${PMETAL_BATCH_HYBRID_CHECKPOINT:?Set to a local Qwen3.5 text checkpoint}"
: "${PMETAL_GRPO_MODEL:?Set to a local trainable Qwen3.5 checkpoint}"
for dir in "$PMETAL_BATCH_HYBRID_CHECKPOINT" "$PMETAL_GRPO_MODEL"; do
    if [[ ! -f "$dir/config.json" || ! -f "$dir/tokenizer.json" ]]; then
        echo "Missing config.json or tokenizer.json in $dir" >&2
        exit 1
    fi
done

run_cases() {
    local crate="$1" count="$2" output
    shift 2
    if ! output=$(cargo test --locked --offline --profile ci -p "$crate" --test integration \
        -- --ignored --exact --nocapture --test-threads=1 "$@"); then
        printf '%s\n' "$output" >&2
        return 1
    fi
    printf '%s\n' "$output"
    # Cargo succeeds when no filter matches. Renamed or removed fixtures must fail here.
    grep -Fq "test result: ok. $count passed; 0 failed;" <<<"$output"
}

serial=(
    batching_real_weights::hybrid_requests_in_a_batch_match_the_single_request_path
    batching_real_weights::a_hybrid_conversation_reuses_the_state_its_earlier_prompt_left
)
PMETAL_BATCH_GDN=0 run_cases pmetal-serve 2 "${serial[@]}"
PMETAL_BATCH_GDN=1 run_cases pmetal-serve 3 "${serial[@]}" \
    batching_real_weights::hybrid_grouped_greedy_first_steps
run_cases pmetal-trainer 2 grpo_real_model::dapo_with_two_updates_per_batch \
    grpo_real_model::gspo_with_two_updates_per_batch
