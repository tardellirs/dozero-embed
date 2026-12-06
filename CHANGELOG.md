# Changelog

## v1.1.0 (2026-12-06)

- **Faster CPU inference.** In PyTorch on CPU, a mixture-of-experts layer that gets a call with ≥ 384 tokens now computes
  only the 2 experts selected for each token, instead of all 8 (the grouped path, `_CPU_GRUPPIERT_MIN_TOKENS`).
  - **Speed:** 1.2–1.55× faster for batches in an interleaved A/B test on Apple M2, for both models, with 1 and 4 threads.
  - **Outputs:** identical. The MTEB-BR scores did not change on 7 tasks, single-vector and MaxSim, for both models.
  - **Unchanged:** single-query latency (the dense path is still used below 384 tokens), GPU inference, and the ONNX export
    (tracing always uses the dense path).
  - The model repositories on Hugging Face ship the same code.

## v1.0.0 (2026-12-06)

- First release: training pipeline, configs, recipe, model-card generators; models and datasets on Hugging Face.
