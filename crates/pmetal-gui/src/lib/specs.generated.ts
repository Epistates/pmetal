// Generated from the job specs in pmetal-core by the `spec_types` test in
// crates/pmetal-gui/src-tauri/src/jobs/typegen.rs. Do not edit by hand:
// change the spec, then run
//   UPDATE_SPEC_TYPES=1 cargo test --manifest-path crates/pmetal-gui/src-tauri/Cargo.toml spec_types

/** The fields each job's form may set, by the spec's own names. */
export interface JobFields {
  train: 'model' | 'dataset' | 'eval_dataset' | 'output_dir' | 'learning_rate' | 'embedding_lr' | 'label_smoothing' | 'z_loss' | 'neftune_alpha' | 'batch_size' | 'epochs' | 'max_seq_len' | 'gradient_accumulation_steps' | 'no_gradient_checkpointing' | 'max_grad_norm' | 'warmup_steps' | 'warmup_ratio' | 'min_lr' | 'wsd_stable_ratio' | 'wsd_decay_style' | 'cosine_num_restarts' | 'polynomial_power' | 'max_steps' | 'logging_steps' | 'eval_steps' | 'save_steps' | 'weight_decay' | 'optimizer' | 'lr_schedule' | 'seed' | 'loss_scale' | 'lora_r' | 'lora_alpha' | 'dora' | 'rslora' | 'lora_dropout' | 'lora_targets' | 'lora_init' | 'loraplus_lr_ratio' | 'quantization' | 'quant_block_size' | 'double_quant' | 'qat' | 'qat_delay' | 'text_column' | 'text_columns' | 'column_separator' | 'prompt_column' | 'response_column' | 'no_sequence_packing' | 'cut_cross_entropy' | 'auto_fit' | 'no_adaptive_lr' | 'ane' | 'stream_layers' | 'no_memory_guard' | 'tune_vision' | 'tune_projector' | 'tune_language' | 'full_finetune' | 'freeze_embeddings' | 'no_memory_check' | 'pack_max_seq_len' | 'distributed_peers' | 'distributed_auto' | 'compression_strategy' | 'gradient_port' | 'topk_ratio' | 'no_error_feedback' | 'diloco_sync_every' | 'zero_stage' | 'resume';
  distill: 'teacher' | 'student' | 'dataset' | 'eval_dataset' | 'output_dir' | 'method' | 'offline' | 'offline_cache' | 'offline_generate' | 'offline_compression' | 'offline_top_k' | 'loss_type' | 'skew_alpha' | 'universal_logit_top_k' | 'temperature' | 'alpha' | 'rationale' | 'rationale_weight' | 'on_policy' | 'on_policy_max_tokens' | 'lora_r' | 'lora_alpha' | 'learning_rate' | 'optimizer' | 'batch_size' | 'epochs' | 'max_seq_len' | 'seed' | 'checkpoint_every' | 'text_column' | 'text_columns' | 'column_separator' | 'prompt_column' | 'response_column' | 'log_metrics' | 'resume' | 'on_policy_temperature' | 'lr_schedule' | 'weight_decay' | 'max_grad_norm' | 'gradient_accumulation_steps' | 'dora' | 'rslora';
  grpo: 'model' | 'dataset' | 'output_dir' | 'num_generations' | 'beta' | 'learning_rate' | 'optimizer' | 'epochs' | 'lora_r' | 'lora_alpha' | 'max_seq_len' | 'max_completion_length' | 'seed' | 'checkpoint_every' | 'dapo' | 'loss_type' | 'num_iterations' | 'reasoning_rewards' | 'vlm' | 'max_image_size' | 'reward_model' | 'reward_model_max_length' | 'reward_model_weight' | 'reward_model_template' | 'reward_cmd' | 'reward_weight' | 'reward_timeout' | 'reward_regex' | 'reward_regex_weight' | 'reward_json' | 'reward_json_schema' | 'reward_json_weight' | 'async_rewards' | 'prompt_column' | 'response_column' | 'grpo_kv_bits' | 'grpo_kv_mode' | 'log_metrics' | 'resume' | 'temperature' | 'top_p' | 'top_k' | 'kl_estimator' | 'epsilon_low' | 'epsilon_high' | 'lr_schedule' | 'weight_decay' | 'max_grad_norm' | 'gradient_accumulation_steps' | 'env_cmd' | 'env_max_turns';
  rlkd: 'model' | 'teacher_model' | 'dataset' | 'output_dir' | 'distill_alpha' | 'final_alpha' | 'anneal_alpha' | 'distill_temperature' | 'num_generations' | 'beta' | 'learning_rate' | 'epochs' | 'lora_r' | 'lora_alpha' | 'max_seq_len' | 'max_completion_length' | 'seed' | 'reasoning_rewards' | 'prompt_column' | 'response_column' | 'log_metrics' | 'reverse_kl' | 'optimizer' | 'lr_schedule' | 'dapo' | 'loss_type' | 'num_iterations' | 'weight_decay' | 'max_grad_norm';
  preference: 'model' | 'dataset' | 'output_dir' | 'loss' | 'beta' | 'simpo_gamma_ratio' | 'label_smoothing' | 'desirable_weight' | 'undesirable_weight' | 'learning_rate' | 'batch_size' | 'gradient_accumulation_steps' | 'epochs' | 'max_steps' | 'warmup_ratio' | 'max_grad_norm' | 'weight_decay' | 'optimizer' | 'lora_r' | 'lora_alpha' | 'full_finetune' | 'freeze_embeddings' | 'no_memory_check' | 'max_prompt_length' | 'max_length' | 'seed' | 'log_metrics' | 'lr_schedule' | 'dora' | 'rslora' | 'lora_dropout';
  embed_train: 'model' | 'dataset' | 'output_dir' | 'loss' | 'pooling' | 'train_projections' | 'temperature' | 'margin' | 'learning_rate' | 'batch_size' | 'epochs' | 'max_seq_len' | 'weight_decay' | 'no_normalize' | 'log_every' | 'seed' | 'lora' | 'lora_r' | 'lora_alpha';
  pretrain: 'arch' | 'shards' | 'eval_shards' | 'seq_len' | 'batch_size' | 'steps' | 'learning_rate' | 'min_lr' | 'warmup_steps' | 'lr_schedule' | 'weight_decay' | 'max_grad_norm' | 'eos_token_id' | 'output_dir' | 'checkpoint_every' | 'resume' | 'model_config' | 'z_loss' | 'document_mask' | 'gradient_accumulation_steps' | 'log_every' | 'eval_every' | 'eval_batches' | 'seed';
  train_mtp: 'model' | 'family' | 'init_mtp' | 'mtp_layers' | 'assistant_layers' | 'num_assistant_tokens' | 'shards' | 'eos_token_id' | 'output' | 'seq_len' | 'batch_size' | 'steps' | 'learning_rate' | 'min_lr' | 'warmup_steps' | 'lr_schedule' | 'weight_decay' | 'max_grad_norm' | 'checkpoint_every' | 'log_every' | 'resume' | 'seed';
  train_draft: 'target' | 'draft' | 'draft_config' | 'shards' | 'eos_token_id' | 'output' | 'seq_len' | 'batch_size' | 'steps' | 'learning_rate' | 'min_lr' | 'warmup_steps' | 'lr_schedule' | 'weight_decay' | 'max_grad_norm' | 'checkpoint_every' | 'log_every' | 'resume' | 'seed';
  train_diffusion: 'model' | 'dataset' | 'output' | 'lora_r' | 'lora_alpha' | 'lora_targets' | 'corrupted_only' | 'quantization' | 'quant_block_size' | 'double_quant' | 'steps' | 'learning_rate' | 'weight_decay' | 'max_grad_norm' | 'max_context_len' | 'checkpoint_every' | 'log_every' | 'seed';
  dflash: 'target' | 'draft' | 'prompt' | 'max_new_tokens' | 'temperature' | 'speculative_tokens' | 'draft_fp8' | 'json' | 'no_chat' | 'tree_budget' | 'block_verify' | 'compare_greedy';
  serve: 'model' | 'tts_model' | 'tts_voice' | 'allowed_controls' | 'stt_model' | 'stt_aligner' | 'image_model' | 'image_quant' | 'image_gen_model' | 'image_gen_quant' | 'music_model' | 'music_precision' | 'music_staged' | 'video_model' | 'video_precision' | 'video_staged' | 'host' | 'port' | 'cors_origin' | 'request_timeout' | 'cache_limit' | 'max_seq_len' | 'auto_layers' | 'resident_layers' | 'experts_dir' | 'ple_model' | 'ple_offload' | 'lora' | 'adapter' | 'max_adapters' | 'fp8' | 'isq' | 'kv_quant' | 'kv_k_bits' | 'kv_v_bits' | 'no_kv_quant' | 'kv_group_size' | 'kv_turboquant' | 'kv_turboquant_preset' | 'ane' | 'ane_max_seq_len' | 'draft_model' | 'mtp' | 'mtp_model' | 'draft_tokens' | 'pld' | 'speculate' | 'draft_tree_budget' | 'continuous_batch' | 'cb_max_slots' | 'cb_max_queue_depth' | 'cb_block_size' | 'cb_max_blocks' | 'cb_exact' | 'max_concurrent' | 'max_body_bytes' | 'max_choices' | 'prefix_cache_entries' | 'prefix_cache_mb' | 'prefix_cache_disk' | 'prefix_cache_disk_mb' | 'pd_role' | 'prefill_bind' | 'prefill_peer' | 'kv_codec' | 'moe_top_k' | 'moe_norm_rescale' | 'loop_layers' | 'expert_cache_mb' | 'target_ram_gb' | 'pin_expert_cache' | 'expert_cache_policy' | 'cache_route' | 'ple_cache_mb' | 'expert_prefetch' | 'residency_bias' | 'adaptive_verify' | 'max_models' | 'dynamic' | 'dist' | 'peer' | 'lan' | 'web_search' | 'check_request';
  bench: 'model' | 'batch_size' | 'seq_len';
  bench_workload: 'preset' | 'model' | 'dataset' | 'experts_dir' | 'inference_context' | 'prompt_samples' | 'max_prompt_tokens' | 'decode_steps' | 'inference_warmup_passes' | 'inference_session_repeats' | 'inference_repeats' | 'train_samples' | 'train_steps' | 'batch_size' | 'max_seq_len' | 'json' | 'output';
  eval: 'model' | 'dataset' | 'task' | 'fewshot' | 'lora' | 'max_seq_len' | 'num_samples' | 'seed' | 'batch_size' | 'max_gen_tokens' | 'output' | 'log_samples' | 'json';
  merge: 'config' | 'model_a' | 'model_b' | 'output' | 'method' | 'base' | 't' | 'weight_a' | 'weight_b' | 'density' | 'lambda_scale' | 'epsilon' | 'gamma' | 'tall_lambda' | 'min_tasks' | 'seed' | 'align_moe_experts' | 'vocab_mismatch' | 'allow_mixed_dtype' | 'dry_run' | 'dtype';
  fuse: 'model' | 'lora' | 'output' | 'alpha' | 'rank' | 'low_memory';
  quantize: 'model' | 'output' | 'imatrix' | 'calibration_dataset' | 'calibration_ctx_size' | 'calibration_chunks' | 'method' | 'lora' | 'kl_calibrate' | 'kl_validate' | 'target_bpw' | 'kl_threshold' | 'importance_percentile' | 'attention_high_precision' | 'edge_layers_high_precision' | 'format' | 'bits' | 'group_size' | 'ple_precision';
  imatrix: 'model' | 'dataset' | 'output' | 'ctx_size' | 'chunks' | 'batch_size';
  pack_experts: 'model' | 'output' | 'bits';
  tokenize: 'input' | 'output' | 'tokenizer' | 'text_column' | 'docs_per_shard';
  vocode: 'model' | 'input' | 'output' | 'chunk_frames';
  speak: 'model' | 'epichord' | 'text' | 'voice' | 'speed' | 'instructions' | 'reference' | 'reference_text' | 'language' | 'output' | 'seed' | 'temperature' | 'top_k' | 'top_p' | 'repetition_penalty' | 'max_frames' | 'text_input';
  transcribe: 'model' | 'epichord' | 'input' | 'language' | 'prompt' | 'aligner' | 'mode' | 'no_punctuation' | 'format' | 'output';
  upscale: 'model' | 'input' | 'output' | 'upscale_factor' | 'recursive' | 'creativity' | 'one_step_t' | 'overlap' | 'quant' | 'color_fix' | 'bit_depth' | 'quality' | 'target_width' | 'target_height' | 'staged' | 'vae_tiling' | 'vae_tile_size' | 'lora' | 'transformer_gguf' | 'save_quantized' | 'profile' | 'video_codec' | 'video_crf' | 'fps' | 'max_frames' | 'no_audio';
  image: 'model' | 'prompt' | 'output' | 'input' | 'strength' | 'width' | 'height' | 'steps' | 'guidance_scale' | 'seed' | 'quant' | 'lora' | 'transformer_gguf';
  compose: 'model' | 'caption' | 'lyrics' | 'output' | 'duration' | 'max_duration' | 'bpm' | 'keyscale' | 'timesignature' | 'score' | 'no_abc' | 'no_music' | 'seed' | 'precision' | 'loop_depth' | 'no_drafter' | 'sampler' | 'steps' | 'redo' | 'cfg_scale' | 'full_context' | 'fixed_window' | 'resident_text_encoders' | 'staged' | 'decoder_fp32';
  video: 'model' | 'prompt' | 'negative_prompt' | 'image' | 'last_image' | 'output' | 'width' | 'height' | 'num_frames' | 'fps' | 'steps' | 'guidance_scale' | 'guidance_scale_2' | 'precision' | 'scheduler' | 'flow_shift' | 'no_staged' | 'vae_tiling' | 'max_sequence_length' | 'seed' | 'video_codec' | 'video_crf';
  train_tts: 'model' | 'dataset' | 'speaker' | 'reference' | 'language' | 'output' | 'epochs' | 'batch_size' | 'learning_rate' | 'warmup_steps' | 'weight_decay' | 'max_grad_norm' | 'lr_schedule' | 'lora_r' | 'seed';
  train_asr: 'model' | 'dataset' | 'replay_dataset' | 'replay_share' | 'eval_dataset' | 'language' | 'output' | 'epochs' | 'batch_size' | 'learning_rate' | 'warmup_steps' | 'weight_decay' | 'max_grad_norm' | 'eval_every' | 'patience' | 'lora_r' | 'lr_schedule' | 'seed';
  decide: 'model' | 'request' | 'max_length' | 'compact';
  ollama_modelfile: 'base' | 'lora' | 'output' | 'template' | 'system' | 'temperature' | 'num_ctx' | 'top_k' | 'top_p' | 'license';
  bench_corpus: 'quick' | 'json' | 'output';
  bench_gen: 'model';
  bench_gdn: 'model' | 'stage' | 'layer' | 'batch_size' | 'seq_len' | 'warmup_iterations' | 'benchmark_iterations' | 'json' | 'output';
  verify: 'model' | 'json';
  upload: 'path' | 'repo' | 'private' | 'revision' | 'message' | 'create_pr' | 'exclude';
  cluster_up: 'gradient_port' | 'discovery_port' | 'min_peers' | 'timeout' | 'status_interval';
}

export type JobKey = keyof JobFields;

/** Runtime field-name lists matching `JobFields`. */
export const JOB_FIELD_NAMES: Record<JobKey, readonly string[]> = {
  train: ['model', 'dataset', 'eval_dataset', 'output_dir', 'learning_rate', 'embedding_lr', 'label_smoothing', 'z_loss', 'neftune_alpha', 'batch_size', 'epochs', 'max_seq_len', 'gradient_accumulation_steps', 'no_gradient_checkpointing', 'max_grad_norm', 'warmup_steps', 'warmup_ratio', 'min_lr', 'wsd_stable_ratio', 'wsd_decay_style', 'cosine_num_restarts', 'polynomial_power', 'max_steps', 'logging_steps', 'eval_steps', 'save_steps', 'weight_decay', 'optimizer', 'lr_schedule', 'seed', 'loss_scale', 'lora_r', 'lora_alpha', 'dora', 'rslora', 'lora_dropout', 'lora_targets', 'lora_init', 'loraplus_lr_ratio', 'quantization', 'quant_block_size', 'double_quant', 'qat', 'qat_delay', 'text_column', 'text_columns', 'column_separator', 'prompt_column', 'response_column', 'no_sequence_packing', 'cut_cross_entropy', 'auto_fit', 'no_adaptive_lr', 'ane', 'stream_layers', 'no_memory_guard', 'tune_vision', 'tune_projector', 'tune_language', 'full_finetune', 'freeze_embeddings', 'no_memory_check', 'pack_max_seq_len', 'distributed_peers', 'distributed_auto', 'compression_strategy', 'gradient_port', 'topk_ratio', 'no_error_feedback', 'diloco_sync_every', 'zero_stage', 'resume'],
  distill: ['teacher', 'student', 'dataset', 'eval_dataset', 'output_dir', 'method', 'offline', 'offline_cache', 'offline_generate', 'offline_compression', 'offline_top_k', 'loss_type', 'skew_alpha', 'universal_logit_top_k', 'temperature', 'alpha', 'rationale', 'rationale_weight', 'on_policy', 'on_policy_max_tokens', 'lora_r', 'lora_alpha', 'learning_rate', 'optimizer', 'batch_size', 'epochs', 'max_seq_len', 'seed', 'checkpoint_every', 'text_column', 'text_columns', 'column_separator', 'prompt_column', 'response_column', 'log_metrics', 'resume', 'on_policy_temperature', 'lr_schedule', 'weight_decay', 'max_grad_norm', 'gradient_accumulation_steps', 'dora', 'rslora'],
  grpo: ['model', 'dataset', 'output_dir', 'num_generations', 'beta', 'learning_rate', 'optimizer', 'epochs', 'lora_r', 'lora_alpha', 'max_seq_len', 'max_completion_length', 'seed', 'checkpoint_every', 'dapo', 'loss_type', 'num_iterations', 'reasoning_rewards', 'vlm', 'max_image_size', 'reward_model', 'reward_model_max_length', 'reward_model_weight', 'reward_model_template', 'reward_cmd', 'reward_weight', 'reward_timeout', 'reward_regex', 'reward_regex_weight', 'reward_json', 'reward_json_schema', 'reward_json_weight', 'async_rewards', 'prompt_column', 'response_column', 'grpo_kv_bits', 'grpo_kv_mode', 'log_metrics', 'resume', 'temperature', 'top_p', 'top_k', 'kl_estimator', 'epsilon_low', 'epsilon_high', 'lr_schedule', 'weight_decay', 'max_grad_norm', 'gradient_accumulation_steps', 'env_cmd', 'env_max_turns'],
  rlkd: ['model', 'teacher_model', 'dataset', 'output_dir', 'distill_alpha', 'final_alpha', 'anneal_alpha', 'distill_temperature', 'num_generations', 'beta', 'learning_rate', 'epochs', 'lora_r', 'lora_alpha', 'max_seq_len', 'max_completion_length', 'seed', 'reasoning_rewards', 'prompt_column', 'response_column', 'log_metrics', 'reverse_kl', 'optimizer', 'lr_schedule', 'dapo', 'loss_type', 'num_iterations', 'weight_decay', 'max_grad_norm'],
  preference: ['model', 'dataset', 'output_dir', 'loss', 'beta', 'simpo_gamma_ratio', 'label_smoothing', 'desirable_weight', 'undesirable_weight', 'learning_rate', 'batch_size', 'gradient_accumulation_steps', 'epochs', 'max_steps', 'warmup_ratio', 'max_grad_norm', 'weight_decay', 'optimizer', 'lora_r', 'lora_alpha', 'full_finetune', 'freeze_embeddings', 'no_memory_check', 'max_prompt_length', 'max_length', 'seed', 'log_metrics', 'lr_schedule', 'dora', 'rslora', 'lora_dropout'],
  embed_train: ['model', 'dataset', 'output_dir', 'loss', 'pooling', 'train_projections', 'temperature', 'margin', 'learning_rate', 'batch_size', 'epochs', 'max_seq_len', 'weight_decay', 'no_normalize', 'log_every', 'seed', 'lora', 'lora_r', 'lora_alpha'],
  pretrain: ['arch', 'shards', 'eval_shards', 'seq_len', 'batch_size', 'steps', 'learning_rate', 'min_lr', 'warmup_steps', 'lr_schedule', 'weight_decay', 'max_grad_norm', 'eos_token_id', 'output_dir', 'checkpoint_every', 'resume', 'model_config', 'z_loss', 'document_mask', 'gradient_accumulation_steps', 'log_every', 'eval_every', 'eval_batches', 'seed'],
  train_mtp: ['model', 'family', 'init_mtp', 'mtp_layers', 'assistant_layers', 'num_assistant_tokens', 'shards', 'eos_token_id', 'output', 'seq_len', 'batch_size', 'steps', 'learning_rate', 'min_lr', 'warmup_steps', 'lr_schedule', 'weight_decay', 'max_grad_norm', 'checkpoint_every', 'log_every', 'resume', 'seed'],
  train_draft: ['target', 'draft', 'draft_config', 'shards', 'eos_token_id', 'output', 'seq_len', 'batch_size', 'steps', 'learning_rate', 'min_lr', 'warmup_steps', 'lr_schedule', 'weight_decay', 'max_grad_norm', 'checkpoint_every', 'log_every', 'resume', 'seed'],
  train_diffusion: ['model', 'dataset', 'output', 'lora_r', 'lora_alpha', 'lora_targets', 'corrupted_only', 'quantization', 'quant_block_size', 'double_quant', 'steps', 'learning_rate', 'weight_decay', 'max_grad_norm', 'max_context_len', 'checkpoint_every', 'log_every', 'seed'],
  dflash: ['target', 'draft', 'prompt', 'max_new_tokens', 'temperature', 'speculative_tokens', 'draft_fp8', 'json', 'no_chat', 'tree_budget', 'block_verify', 'compare_greedy'],
  serve: ['model', 'tts_model', 'tts_voice', 'allowed_controls', 'stt_model', 'stt_aligner', 'image_model', 'image_quant', 'image_gen_model', 'image_gen_quant', 'music_model', 'music_precision', 'music_staged', 'video_model', 'video_precision', 'video_staged', 'host', 'port', 'cors_origin', 'request_timeout', 'cache_limit', 'max_seq_len', 'auto_layers', 'resident_layers', 'experts_dir', 'ple_model', 'ple_offload', 'lora', 'adapter', 'max_adapters', 'fp8', 'isq', 'kv_quant', 'kv_k_bits', 'kv_v_bits', 'no_kv_quant', 'kv_group_size', 'kv_turboquant', 'kv_turboquant_preset', 'ane', 'ane_max_seq_len', 'draft_model', 'mtp', 'mtp_model', 'draft_tokens', 'pld', 'speculate', 'draft_tree_budget', 'continuous_batch', 'cb_max_slots', 'cb_max_queue_depth', 'cb_block_size', 'cb_max_blocks', 'cb_exact', 'max_concurrent', 'max_body_bytes', 'max_choices', 'prefix_cache_entries', 'prefix_cache_mb', 'prefix_cache_disk', 'prefix_cache_disk_mb', 'pd_role', 'prefill_bind', 'prefill_peer', 'kv_codec', 'moe_top_k', 'moe_norm_rescale', 'loop_layers', 'expert_cache_mb', 'target_ram_gb', 'pin_expert_cache', 'expert_cache_policy', 'cache_route', 'ple_cache_mb', 'expert_prefetch', 'residency_bias', 'adaptive_verify', 'max_models', 'dynamic', 'dist', 'peer', 'lan', 'web_search', 'check_request'],
  bench: ['model', 'batch_size', 'seq_len'],
  bench_workload: ['preset', 'model', 'dataset', 'experts_dir', 'inference_context', 'prompt_samples', 'max_prompt_tokens', 'decode_steps', 'inference_warmup_passes', 'inference_session_repeats', 'inference_repeats', 'train_samples', 'train_steps', 'batch_size', 'max_seq_len', 'json', 'output'],
  eval: ['model', 'dataset', 'task', 'fewshot', 'lora', 'max_seq_len', 'num_samples', 'seed', 'batch_size', 'max_gen_tokens', 'output', 'log_samples', 'json'],
  merge: ['config', 'model_a', 'model_b', 'output', 'method', 'base', 't', 'weight_a', 'weight_b', 'density', 'lambda_scale', 'epsilon', 'gamma', 'tall_lambda', 'min_tasks', 'seed', 'align_moe_experts', 'vocab_mismatch', 'allow_mixed_dtype', 'dry_run', 'dtype'],
  fuse: ['model', 'lora', 'output', 'alpha', 'rank', 'low_memory'],
  quantize: ['model', 'output', 'imatrix', 'calibration_dataset', 'calibration_ctx_size', 'calibration_chunks', 'method', 'lora', 'kl_calibrate', 'kl_validate', 'target_bpw', 'kl_threshold', 'importance_percentile', 'attention_high_precision', 'edge_layers_high_precision', 'format', 'bits', 'group_size', 'ple_precision'],
  imatrix: ['model', 'dataset', 'output', 'ctx_size', 'chunks', 'batch_size'],
  pack_experts: ['model', 'output', 'bits'],
  tokenize: ['input', 'output', 'tokenizer', 'text_column', 'docs_per_shard'],
  vocode: ['model', 'input', 'output', 'chunk_frames'],
  speak: ['model', 'epichord', 'text', 'voice', 'speed', 'instructions', 'reference', 'reference_text', 'language', 'output', 'seed', 'temperature', 'top_k', 'top_p', 'repetition_penalty', 'max_frames', 'text_input'],
  transcribe: ['model', 'epichord', 'input', 'language', 'prompt', 'aligner', 'mode', 'no_punctuation', 'format', 'output'],
  upscale: ['model', 'input', 'output', 'upscale_factor', 'recursive', 'creativity', 'one_step_t', 'overlap', 'quant', 'color_fix', 'bit_depth', 'quality', 'target_width', 'target_height', 'staged', 'vae_tiling', 'vae_tile_size', 'lora', 'transformer_gguf', 'save_quantized', 'profile', 'video_codec', 'video_crf', 'fps', 'max_frames', 'no_audio'],
  image: ['model', 'prompt', 'output', 'input', 'strength', 'width', 'height', 'steps', 'guidance_scale', 'seed', 'quant', 'lora', 'transformer_gguf'],
  compose: ['model', 'caption', 'lyrics', 'output', 'duration', 'max_duration', 'bpm', 'keyscale', 'timesignature', 'score', 'no_abc', 'no_music', 'seed', 'precision', 'loop_depth', 'no_drafter', 'sampler', 'steps', 'redo', 'cfg_scale', 'full_context', 'fixed_window', 'resident_text_encoders', 'staged', 'decoder_fp32'],
  video: ['model', 'prompt', 'negative_prompt', 'image', 'last_image', 'output', 'width', 'height', 'num_frames', 'fps', 'steps', 'guidance_scale', 'guidance_scale_2', 'precision', 'scheduler', 'flow_shift', 'no_staged', 'vae_tiling', 'max_sequence_length', 'seed', 'video_codec', 'video_crf'],
  train_tts: ['model', 'dataset', 'speaker', 'reference', 'language', 'output', 'epochs', 'batch_size', 'learning_rate', 'warmup_steps', 'weight_decay', 'max_grad_norm', 'lr_schedule', 'lora_r', 'seed'],
  train_asr: ['model', 'dataset', 'replay_dataset', 'replay_share', 'eval_dataset', 'language', 'output', 'epochs', 'batch_size', 'learning_rate', 'warmup_steps', 'weight_decay', 'max_grad_norm', 'eval_every', 'patience', 'lora_r', 'lr_schedule', 'seed'],
  decide: ['model', 'request', 'max_length', 'compact'],
  ollama_modelfile: ['base', 'lora', 'output', 'template', 'system', 'temperature', 'num_ctx', 'top_k', 'top_p', 'license'],
  bench_corpus: ['quick', 'json', 'output'],
  bench_gen: ['model'],
  bench_gdn: ['model', 'stage', 'layer', 'batch_size', 'seq_len', 'warmup_iterations', 'benchmark_iterations', 'json', 'output'],
  verify: ['model', 'json'],
  upload: ['path', 'repo', 'private', 'revision', 'message', 'create_pr', 'exclude'],
  cluster_up: ['gradient_port', 'discovery_port', 'min_peers', 'timeout', 'status_interval'],
};

/** `pmetal infer`'s spec, as the chat sends it. Every field may be left out. */
export interface InferSpec {
  adaptive_verify?: boolean;
  ane?: boolean;
  ane_max_seq_len?: number;
  ane_weights?: 'fp16' | 'int8' | 'lut6' | 'lut4';
  audio?: string[];
  auto_layers?: boolean;
  backend?: 'auto' | 'standard' | 'ane' | 'direct-metal';
  benchmark?: boolean;
  benchmark_iters?: number;
  benchmark_prompt_tokens?: number | null;
  cache_route?: boolean;
  chat?: boolean;
  chat_template_kwargs?: string | null;
  detect_repetition?: boolean;
  draft_model?: string | null;
  expert_cache_mb?: number | null;
  expert_cache_policy?: 'slru' | 'lfu' | 'lru' | 'expected-reuse' | null;
  expert_prefetch?: 'auto' | 'on' | 'off';
  experts_dir?: string | null;
  fp8?: boolean;
  frequency_penalty?: number | null;
  hide_thinking?: boolean;
  image?: string[];
  isq?: string | null;
  isq_imatrix?: string | null;
  json?: boolean;
  kv_group_size?: number;
  kv_k_bits?: number | null;
  kv_qjl?: boolean;
  kv_quant?: number | null;
  kv_quant_preset?: 'q2_5' | 'q3_5' | null;
  kv_turboquant?: boolean;
  kv_turboquant_preset?: 'q2_5' | 'q3_5' | null;
  kv_v_bits?: number | null;
  loop_layers?: string | null;
  lora?: string | null;
  max_tokens?: number | null;
  messages_file?: string | null;
  min_p?: number | null;
  mode?: 'auto' | 'thinking-general' | 'thinking-coding' | 'instruct-general' | 'instruct-reasoning';
  model?: string;
  moe_norm_rescale?: boolean;
  moe_top_k?: number | null;
  mtp?: boolean;
  mtp_draft_tokens?: number;
  mtp_model?: string | null;
  no_kv_quant?: boolean;
  no_preserve_thinking?: boolean;
  no_thinking?: boolean;
  output_audio?: string | null;
  pin_expert_cache?: boolean;
  pld?: boolean;
  pld_draft_tokens?: number;
  ple_cache_mb?: number | null;
  ple_model?: string | null;
  ple_offload?: 'auto' | 'off' | 'on' | 'disable';
  prefill_step_size?: number;
  presence_penalty?: number | null;
  profile_layers?: boolean;
  profile_output?: string | null;
  prompt?: string;
  reasoning_effort?: string | null;
  ref_audio?: string | null;
  repetition_penalty?: number | null;
  residency_bias?: number | null;
  resident_layers?: number | null;
  seed?: number | null;
  stop_token?: string[];
  system?: string | null;
  target_ram_gb?: number | null;
  temperature?: number | null;
  thinking_budget?: number | null;
  tools?: string | null;
  top_k?: number | null;
  top_logits?: number | null;
  top_p?: number | null;
  tts_steps?: number | null;
  video?: string[];
  video_fps?: number | null;
}
