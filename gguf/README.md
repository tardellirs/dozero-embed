# DoZero in llama.cpp (GGUF)

Both DoZero models run in [llama.cpp](https://github.com/ggml-org/llama.cpp) as GGUF files, under a new `dozero`
architecture.

> **This needs a patched llama.cpp.** The DoZero architecture (bidirectional GQA attention with RoPE, RMSNorm, a top-2
> mixture-of-experts with exact GELU plus a shared expert, and mean pooling) is not in upstream llama.cpp yet. Stock
> llama.cpp builds, Ollama and LM Studio cannot load these files.

Ready-made files: [DoZero-Embed-PT-1.5M-GGUF](https://huggingface.co/tardellirs/DoZero-Embed-PT-1.5M-GGUF) and
[DoZero-Embed-PT-7.5M-GGUF](https://huggingface.co/tardellirs/DoZero-Embed-PT-7.5M-GGUF), in F16 and Q8_0.

## Build the patched llama.cpp

```bash
git clone --depth 1 --branch b13036 https://github.com/ggml-org/llama.cpp
cd llama.cpp
git apply ../dozero-embed/gguf/dozero_llamacpp.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-embedding llama-quantize llama-tokenize llama-server
```

The patch was checked on Linux x86 (AMD EPYC) and macOS arm64 (Apple M2). It touches 13 files (+431 lines):
- the `dozero` architecture;
- exact (erf) GELU in `build_moe_ffn`;
- two Unigram tokenizer options (lowercasing, Unicode whitespace) that reproduce the Hugging Face tokenizer;
- a small test tool, `llama-dozero-embed`.

## Embed

```bash
# one text per line; mean pooling, L2-normalized
./build/bin/llama-embedding -m DoZero-Embed-PT-7.5M-F16.gguf -f texts.txt \
    --pooling mean --embd-normalize 2 --embd-output-format array -c 8192 -b 8192 -ub 8192
```

`llama-server -m ... --embeddings --pooling mean` serves an OpenAI-compatible `/v1/embeddings` endpoint.

## Convert yourself

```bash
huggingface-cli download tardellirs/DoZero-Embed-PT-7.5M --revision single-vector --local-dir dz-7.5M
python convert_dozero.py dz-7.5M DoZero-Embed-PT-7.5M-F16.gguf --outtype f16 --llama-cpp llama.cpp   # needs ugm_charsmap.py next to it
./llama.cpp/build/bin/llama-quantize DoZero-Embed-PT-7.5M-F16.gguf DoZero-Embed-PT-7.5M-Q8_0.gguf Q8_0
```

The converter folds the hash embedding (`LayerNorm(Linear(Embedding(id)))`, which has no context dependency) into a
plain token-embedding table, then maps and transposes the other weights.

## Quality and speed

Cosine to the sentence-transformers embeddings, single-vector view, on 400 texts:

| Model | F32 | F16 | Q8_0 | Q4_K_M |
|---|---|---|---|---|
| 1.5M (min / mean) | 0.99988 / 1.000000 | 0.99924 / 0.999998 | 0.99546 / 0.99981 | 0.99452 / 0.99846 |
| 7.5M (min / mean) | 0.99953 / 0.999999 | 0.99933 / 0.999996 | 0.99769 / 0.99986 | 0.99430 / 0.99827 |

- **Why F32 is not exactly 1.0:** a few tokens sit on a near-tie between the 2nd and 3rd expert, and rounding flips the
  top-2 choice.
- **Q4_K_M:** it agrees with PyTorch on the top-1 passage for only ~92% of queries, so it is not published.
- **Your own check:** `check_parity.py` compares your own texts.

Speed on a 4-vCPU AMD EPYC 7B12, in passages of ~130 tokens per second, all three backends in one earlier run with the bare
encoder (the uniform benchmark in the main README, through sentence-transformers, gives 390 and 80 for PyTorch):

| Setup | 1.5M | 7.5M |
|---|---|---|
| llama.cpp, 4 contexts × 1 thread, batch 1 | **400** | **76** |
| PyTorch (v1.1), 4 threads, batches of 32 | 345 | 63 |
| ONNX Runtime fp32, 4 threads, batches of 32 | 213 | 40 |

- **Best setup:** run several single-threaded contexts with small batches.
- **Large batches:** they are slower in llama.cpp, because all the sequences of a batch share one attention matrix.
- **Quantization:** it only shrinks the files; it does not speed these models up.

## Limits

- **Tokenizer:** the converter writes a small `precompiled_charsmap` (`ugm_charsmap.py`) with the two quote rules of
  the Hugging Face tokenizer (` `` ` and `''` → `"`) and Unicode whitespace. The GGUF then tokenizes 1,018 of 1,020 test
  texts exactly like Hugging Face, including all 1,000 corpus passages. The two exceptions are the Turkish dotted `İ`
  and a tie on a 300-character run of one letter.
- **MaxSim view:** use `--pooling none` to get the per-token outputs. They match PyTorch, but the multi-vector view also
  needs the 128-d `1_Dense` projection from the main branch, which is not in the GGUF.
- **Long inputs:** inputs longer than 512 tokens are not supported, which matches the model.
