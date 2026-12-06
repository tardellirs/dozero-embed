# DoZero recipe

These are the commands and arguments behind the released models.
- **Data:** paths default to `data/` (override with `DATA_DIR`).
- **Results:** results go to `results/` (override with `RESULTS_DIR`).
- **Hardware:** every GPU step ran on one 48 GB GPU, an A6000. Stage 1 and stage 2 run the student in fp32.

## 0. Environments

There are two Python environments, because `pylate` pins older versions of sentence-transformers and transformers.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt                    # everything except the three scripts below
python -m venv .venv-pylate && .venv-pylate/bin/pip install -r requirements-stage2.txt   # calibrate_kd_temp.py, train_dual_view.py, dev_syn_eval.py
```

**MTEB-BR in `mteb`.** The MTEB-BR tasks are being upstreamed to `mteb` ([PR #5936](https://github.com/embeddings-benchmark/mteb/pull/5936)).
- **Install:** `requirements.txt` installs `mteb` from that PR branch.
- **Task list:** the scripts read the list of the 21 tasks from `pipeline/6_eval/task_types.json`. They use
  `mteb.get_benchmark("MTEB-BR (por, v1)")` when your `mteb` has it.
- **Why 20 vs 21:** the PR adds 20 tasks, and the 21st (Assin2STS) was already in `mteb`.

Stage 2 also needs two ColBERT checkpoints on disk:
- `models/colbert-1.5M` = `VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M`. Only its sentence-transformers module
  configs are used: the query and document prefixes and lengths, and the reference target for calibration.
- `models/colbert-27M` = `VAGOsolutions/SauerkrautLM-MoEdernColBERT-27M`, the MaxSim teacher.

```bash
huggingface-cli download VAGOsolutions/SauerkrautLM-MoEdernColBERT-1.5M --local-dir models/colbert-1.5M
huggingface-cli download VAGOsolutions/SauerkrautLM-MoEdernColBERT-27M --local-dir models/colbert-27M
```

## 1. Data and teacher vectors

The output of this step is published as [DoZero-Distill-PT](https://huggingface.co/datasets/tardellirs/DoZero-Distill-PT)
(CPF numbers masked). To skip it, download that dataset into `data/`, renaming `teacher_sent/` to `sent_parts/` and
`teacher/` to `teacher_parts/`. `teacher_pairs.py` still has to run for `data/qwen_pairs.npz`.

```bash
# texts.jsonl: 600k FineWeb-2 por_Latn chunks of <= 100 words. pairs.jsonl: 117,495 pairs (ExtraGLUE pt-BR + FineWeb pseudo-pairs).
# Both are decontaminated against every string of the 21 MTEB-BR sources (13-word shingles + blocked source domains).
DATA_DIR=data N_TEXTS=600000 python pipeline/1_data/prep_data.py

# Qwen3-Embedding-8B vectors (no instruction, normalized, fp16) in resumable blocks of 8,192 texts
DATA_DIR=data python pipeline/1_data/teacher_texts.py                      # data/teacher_parts/
DATA_DIR=data N_SENT=200000 python pipeline/1_data/teacher_sentences.py    # data/sent.jsonl + data/sent_parts/
DATA_DIR=data python pipeline/1_data/teacher_pairs.py                      # data/qwen_pairs.npz (both sides of every pair)
```

## 2. Tokenizer

The released tokenizer is in `configs/*/tokenizer.json`: a Portuguese 16k Unigram, NFC, lowercased, accents kept. It was
trained on the corpus of the time, with the SauerkrautLM-MoEdernColBERT-1.5M tokenizer as the template for special tokens
and pre-tokenization. To retrain one:

```bash
DATA_DIR=data python pipeline/2_tokenizer/train_tokenizer.py configs/dozero-7.5M/tokenizer.json tok_pt16k 16000
```

## 3. Random init and stage 1 (single vector)

```bash
python pipeline/3_single_vector/make_scratch.py configs/dozero-7.5M init/dozero-7.5M 0   # 6 layers, hidden 256, hash 64
python pipeline/3_single_vector/make_scratch.py configs/dozero-1.5M init/dozero-1.5M 0   # 2 layers, hidden 128, hash 32

python pipeline/3_single_vector/train_single_vector.py students/sv-7.5M --init init/dozero-7.5M \
  --epochs 12 --lr 3e-4 --emb_lr 1e-3 --bs 512 --maxlen 128 \
  --mnrl 0.3 --sent 1 --tau 0.1 --rel 4.0 --noacc 0.15 --holdout 2048 --data_dir data
# 1.5M: same command with --init init/dozero-1.5M; the released 1.5M ran without --holdout (the flag did not exist yet)
```

The losses:
- 2·(1 − cos) to the teacher, through a train-only projection;
- a relational KL over the batch (τ = 0.1);
- 0.3 × MNRL on the pairs;
- the MoE auxiliary losses.

15% of the inputs are accent-stripped (`--noacc`). The result is 46.8 macro as a single vector for the 7.5M and 44.6 for
the 1.5M.

## 4. Synthetic search queries

The final pairs of this step (with negatives) are published as
[DoZero-Queries-PT](https://huggingface.co/datasets/tardellirs/DoZero-Queries-PT). Its `passage_id` and
`hard_negative_ids` index `texts.jsonl` of DoZero-Distill-PT.

There were two rounds of the same pipeline, a pilot (`p1`) and the main round (`r2`):
- **Chunks:** 302,658 in total.
- **Generated queries:** ~576k (95,766 in p1, 480,400 in r2).
- **Kept after filtering:** ~431k.

```bash
mkdir -p r2

# 4.1 choose chunks (inside the data dir; reads texts.jsonl). The junk pre-filter runs first; the first selection reserves
#     3,000 chunks as dev_syn; 35% of each selection is domain-targeted; later selections exclude earlier ones.
#     Released models: p1 = 51,734 chunks, made with an earlier version of this script (see its docstring), and
#     r2 = 185,924 + 65,000 chunks, from two selections.
cd data
python ../pipeline/4_synthetic_queries/select_chunks.py 48734 p1
python ../pipeline/4_synthetic_queries/select_chunks.py 250924 r2 sel_p1.jsonl
cd ..

# 4.2 two typed queries per chunk with Qwen4-35B-A3B on OpenRouter, then the validity/type gates (run in data/)
export OPENROUTER_API_KEY=...
TEXTS=data/texts.jsonl python pipeline/4_synthetic_queries/generate_queries.py data/sel_p1.jsonl r2/gen_p1.jsonl 32
TEXTS=data/texts.jsonl python pipeline/4_synthetic_queries/generate_queries.py data/sel_r2.jsonl r2/gen_r2.jsonl 32
cd data && python ../pipeline/4_synthetic_queries/check_generation.py ../r2/gen_r2.jsonl && cd ..

# 4.3 filter, decontaminate (exact, 6-word shingles, cosine), Qwen3 round trip (keep rank <= 3 of 600k) and top-64 negatives.
#     Two calls, one per round. The main round sees the pilot's dev_syn chunks and pairs, so nothing leaks between rounds.
cd r2
python ../pipeline/4_synthetic_queries/filter_and_mine.py --dump_bench bench.jsonl     # MTEB-BR strings, once
python ../pipeline/4_synthetic_queries/filter_and_mine.py --gen gen_p1.jsonl --texts ../data/texts.jsonl \
  --teacher_parts ../data/teacher_parts --out_dir . --tag p1 --bench bench.jsonl
python ../pipeline/4_synthetic_queries/filter_and_mine.py --gen gen_r2.jsonl --texts ../data/texts.jsonl \
  --teacher_parts ../data/teacher_parts --out_dir . --tag r2 --bench bench.jsonl --instr query \
  --holdout_range 800000 --dev_gen gen_p1.jsonl --prev_pairs pairs_p1.jsonl pairs_p1_extra.jsonl dev_syn_p1.jsonl
cd ..

# 4.4 the stage-2 data dir = old pairs + the synthetic pairs (with pos, rank, neg) + the query vectors
python pipeline/4_synthetic_queries/merge_pairs.py --old data \
  --new_pairs r2/pairs_p1.jsonl,r2/pairs_r2.jsonl --new_vec r2/qwen_pairs_p1.npz,r2/qwen_pairs_r2.npz \
  --old_vec data/qwen_pairs.npz --out data_r2
```

Stage 2 trains on 548k pairs: the 117k original pairs plus ~431k synthetic ones. `dev_syn_eval.py` measures both views on
the held-out `dev_syn` queries.

## 5. Stage 2 (dual view), in the pylate environment

```bash
# temperature for the 27M teacher: its MaxSim target gets the entropy of the 1.5M ColBERT target on the same matrices
DATA=data_r2 REF=models/colbert-1.5M OUT=results/calib python pipeline/5_dual_view/calibrate_kd_temp.py 27=models/colbert-27M

python pipeline/5_dual_view/train_dual_view.py students/dozero-7.5M --init students/sv-7.5M \
  --epochs 6 --lr 3e-4 --emb_lr 1e-3 --head_lr 1e-3 --head_init random --head_out 128 \
  --mnrl 0.3 --sent 1 --tau 0.1 --rel 4.0 --noacc 0.15 --holdout 2048 \
  --mv 1.0 --mv_bs 128 --doclen 180 \
  --kd 1.0 --kd_teacher models/colbert-27M --kd_temp 1.23 --cb_base models/colbert-1.5M \
  --data_dir data_r2 --hold_pairs_n 117495 \
  --hn 2 --hn_strata 2-10,11-30,31-64 --fn_mask 0.95 --fn_win 3 --fn_vec data_r2/qwen_pairs.npz --max_rank 3
# 1.5M: same command with --init students/sv-1.5M
```

- **`--kd_temp`:** the calibration gives 1.21 to 1.23 depending on the batch format. The released runs used 1.23, the
  value calibrated in the pilot.
- **1.5M run:** the Qwen vectors of the main-round queries were zeros, so the in-batch part of the false-negative mask
  (`--fn_vec`) was inactive for those pairs. The mined-negative mask was unaffected.

What stage 2 adds:
- **MaxSim MNRL** over the batch plus 2 mined negatives per query, one from each rank band.
- **False-negative mask:** candidates scoring ≥ 0.95 × the positive under Qwen3, and chunks of the same document, are masked.
- **Teacher KL:** KL to the 27M teacher's MaxSim scores.
- **Stage-1 losses** stay on.
- **MaxSim head:** a random hidden→128 Dense.

## 6. Evaluation

```bash
python pipeline/6_eval/eval_mteb_br.py students/dozero-7.5M       # single vector, 21 tasks -> results/resB/
python pipeline/6_eval/eval_maxsim.py students/dozero-7.5M        # MaxSim, 8 search tasks  -> results/resM/
python pipeline/6_eval/macro.py results/resB/*.json
python pipeline/6_eval/eval_external_dev.py sv students/dozero-7.5M   # PT tasks outside MTEB-BR
```

**How models were chosen:**
- **Final checkpoints, teacher and data:** chosen on the external dev set and `dev_syn`. MTEB-BR was reported for every
  run, but not used to choose.
- **Base hyperparameters:** inherited from an earlier 1.5M project that was tuned on MTEB-BR. These are the loss
  weights, τ, `--noacc` and the 16k × 32 vocabulary/hash.

`pipeline/7_export/mteb_meta.py` holds the `ModelMeta` used for the official leaderboard run.

## 7. Export

```bash
python pipeline/7_export/make_st.py students/dozero-7.5M export/sv-7.5M     # single-vector sentence-transformers dir
python pipeline/7_export/export_onnx.py export/sv-7.5M export/sv-7.5M/onnx  # fp32 ONNX encoder (+ an int8 copy; not faster here)
python pipeline/7_export/bench_cpu.py bench.json --model 7.5M=export/sv-7.5M --texts data/texts.jsonl --queries r2/gen_r2.jsonl
```

The multi-vector branch is the stage-2 student directory itself (encoder + `1_Dense`), without `proj.pt` and
`train_args.json`. `patch_layer_types.py` renames the legacy `"attn_moe"` layer type to `"moe"`. It is only needed for
checkpoints made before this release.

## Ablations (7.5M, single model, MTEB-BR)

| Setup | Macro |
|---|---|
| KD teacher MoEdernColBERT-1.5M | 47.0 |
| KD teacher MoEdernColBERT-27M | 47.8 |
| KD teacher MoEdernColBERT-115M | 47.4 |
| KD teacher Qwen3-8B cosines | 46.9 |
| 27M teacher + 70k synthetic pairs | 48.6 |
| 27M teacher + 431k synthetic pairs + hard negatives (released) | **50.0** |

The data was the bottleneck, not the teacher. For the 1.5M, the 27M and 1.5M teachers tie (48.6 vs 48.5).
