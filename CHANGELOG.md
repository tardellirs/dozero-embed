# Changelog

## v1.3.0 (2026-12-08)

- **DoZero-Embed-PT-37.5M (research preview).** `DoZero("37.5M")` loads
  [tardellirs/DoZero-Embed-PT-37.5M](https://huggingface.co/tardellirs/DoZero-Embed-PT-37.5M): 8 layers × 400, 16
  experts × 200 (top-2), ~10.7M active parameters. MTEB-BR 51.1 as one model (49.2 single vector; MaxSim retrieval 53.1,
  reranking 47.8), +1.1 over the 7.5M at ~2.6× its CPU cost, so the 7.5M stays the recommended model. It is on the
  MTEB-BR leaderboard (official run, 2026-12-08).
- **Uniform CPU benchmark.** All models measured in one run through sentence-transformers `encode` (tokenization and
  pooling included) on an AMD EPYC 7B12, 4 cores: 390, 80 and 30 passages/s for the 1.5M, 7.5M and 37.5M
  (multilingual-e5-small: 22). The README and the model cards now use these numbers. In a same-run comparison, PyTorch
  is 1.3–1.7× faster than ONNX Runtime for batches; for one query at a time ONNX is faster only for the 1.5M.
- **Cards:** the family table, results and Pareto chart include the 37.5M.
- **GGUF tokenizer.** The converter now writes a `precompiled_charsmap` with the quote rules and Unicode whitespace of
  the Hugging Face tokenizer. Exact tokenization rises to 1,018 of 1,020 test texts, including all 1,000 corpus
  passages, and the GGUF files on the Hub were regenerated.

## v1.2.0 (2026-12-06)

- **`dozero` package.** Install with `pip install git+https://github.com/tardellirs/dozero-embed`.
  - **API:** the `DoZero` class has `encode` (single vector, normalized), `similarity`, `search` (MaxSim or single vector),
    `index` (embed the documents once, search many times) and `encode_queries` / `encode_documents` (MaxSim token vectors).
    It hides the two model branches, `trust_remote_code` and the MaxSim scoring.
  - **CLI:** the `dozero` command has `search`, `similarity` and `encode`.
  - **Index files:** `index.save()` / `Index.load()` keep an embedded index on disk.
  - **Checked against misuse:** blank documents are never returned, a string passed as `docs` raises an error,
    a local single-vector copy is refused for MaxSim instead of silently scoring wrong, and the CLI gives clear errors.
  - **Tests:** tested with transformers 5.12 to 5.26 and torch 2.6+, on Python 3.10 and 3.12.
- **GGUF / llama.cpp.** The `gguf/` folder has:
  - a patch adding a `dozero` architecture to llama.cpp (tag b13036), with exact-GELU MoE and Unigram tokenizer options;
  - a converter and a parity check.
  - The GGUF files (F16, Q8_0) are on the Hub as `tardellirs/DoZero-Embed-PT-{1.5M,7.5M}-GGUF`. F16 matches PyTorch with
    cosine ≥ 0.9998, and `llama-server` serves `/v1/embeddings`.

## v1.1.0 (2026-12-06)

- **Faster CPU inference.** In PyTorch on CPU, a mixture-of-experts layer that gets a call with ≥ 384 tokens now computes
  only the 2 experts selected for each token, instead of all 8 (the grouped path, `_CPU_GRUPPIERT_MIN_TOKENS`).
  - **Speed:** 1.6–2.2× faster for batches on an AMD EPYC 7B12 cloud VM (4 vCPUs), and 1.2–1.55× in an interleaved
    A/B test on Apple M2, for both models, with 1 and 4 threads. For batches it is now faster than the ONNX export.
  - **Outputs:** identical. The MTEB-BR scores did not change on 7 tasks, single-vector and MaxSim, for both models.
  - **Unchanged:** single-query latency (the dense path is still used below 384 tokens), GPU inference, and the ONNX export
    (tracing always uses the dense path).
  - The model repositories on Hugging Face ship the same code.

## v1.0.0 (2026-12-06)

- First release: training pipeline, configs, recipe, model-card generators; models and datasets on Hugging Face.
