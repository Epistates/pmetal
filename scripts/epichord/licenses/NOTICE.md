# Epichord speech engine

This crate began as a Rust port of the Epi native speech engine. It uses MLX (Apple) through the `mlx-rs` bindings, with inference graphs adapted from MLX Audio 0.6.12 (Prince Canuma and Neywa Labs) and the Hugging Face Transformers implementation of Cohere Transcribe 2.0, and US and British pronunciation lexicons derived from Misaki 0.9.4 (hexgrad). The accompanying license files cover these libraries. The graphs use different memory layouts, Metal kernels and streaming caches than the references.

Model weights are not bundled. The loaders read local snapshots of:

- Cohere Transcribe 2.0 and 2.0 Nano ([CohereLabs](https://huggingface.co/CohereLabs), original BF16) and the [MLX 8-bit conversion of Nano](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit).
- Kokoro-82M ([hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), original PyTorch release) and its [MLX BF16 conversion](https://huggingface.co/mlx-community/Kokoro-82M-bf16).

See the corresponding model cards for model terms. Revisions this crate was validated against, with sizes and SHA-256 digests, are in `assets/models.json`.

The optional ONNX backend uses [ort](https://github.com/pykeio/ort) and [RustFFT](https://github.com/ejmahler/RustFFT) (MIT or Apache-2.0) with a separately installed [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT). The [Nano](https://huggingface.co/onnx-community/cohere-transcribe-2.0-nano-ONNX) and [Kokoro](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) exports are distributed separately under Apache-2.0. NVIDIA components are installed separately under NVIDIA's terms.
