# GSQ-RCO benchmark archive

The December 11 comparison used llama.cpp to benchmark the publisher’s mixed-format GGUF. This was a separate experiment. The project serves inference through `build/qwen4_m5` on port 8080. The published GGUF requires tensor formats that the native loader and Metal kernels do not currently implement. The downloaded weights remain available locally.

## Local measurements

Apple M5 Pro, 24 GiB, macOS 26.6.2. The tuning runs used an 8,192-token context, one slot, temperature zero, seed 42 and reasoning off. Each workload had a warm-up followed by three timed requests at 96 output tokens. Values are median output tokens per second over the entire HTTP request, including any prompt processing. The coding workload asks for an interval-merging function; the prose workload asks about urban heat. Kitani used its existing native server configuration on port 8080, including DFlash2 and a 262,144-token context.

| Model and configuration | Coding | Prose |
|---|---:|---:|
| GSQ, ordinary decoding | 60.4 | 62.4 |
| GSQ, one-token MTP | 76.0 | 58.5 |
| GSQ, two-token MTP | 83.8 | 54.5 |
| GSQ, three-token MTP | 82.1 | 50.0 |
| Kitani, native DFlash2 | 98.9 | 66.7 |

Two-token MTP gave the highest coding throughput. Ordinary decoding gave the highest prose throughput for GSQ. All four GSQ configurations passed arithmetic, strict JSON, an executable SQLite query, record retrieval, and structured tool calling. These short checks measure local serving behavior; the publisher reports broader model evaluations in the model card.

At the tested 32,768-token context setting, two-token MTP measured **81.8 tokens/s on code** and **55.0 tokens/s on prose**. An additional retrieval request correctly returned `552` from a 27,482-token prompt. Pi returned `391` for 17 × 23 with thinking set to both `off` and `high`.

## NanoAttention comparison

The upstream RTX PRO 6000 benchmark reached 370.1 output tokens/s at one concurrent request. Its 6,950 tokens/s result sums the output of 640 concurrent requests, or about 10.9 tokens/s per request. The single-request test used greedy decoding with a DFlash2 drafter. Hardware, weight format, and batch size all matter when comparing these numbers with the local Pi endpoint. [Benchmark report](https://standardharness.com/research/qwen4-rtx-pro-6000/) · [NanoAttention source](https://github.com/justrach/nanoattention/tree/v0.3.85)

### Native format feasibility

The downloaded target uses six IQ types across 120 routed expert tensors. IQ3_S accounts for 66 tensors and IQ3_XXS for 10. An independent IQ3_S decoder matched the reference float values bit for bit on 801,792 sampled weights across all 66 tensors. Repacking those groups into the engine’s affine formats would change values. Of 12,528 sampled 64-weight groups, 10,855 used more than 16 distinct levels.

The native tokenizer and GGUF agreed on all 248,077 existing vocabulary entries and 247,587 merge entries. The GGUF also carries 243 unused IDs and a separate BF16 Engram table. A native loader must preserve the table’s head offsets, hash multipliers and hash-specific EOS ID. The GGUF stores the DeltaNet recurrence coefficient in a different parameterization from the engine’s stored log magnitude.

Counting stored weight bytes gives about 378 MB for one full set of GSQ routed experts per token versus 440 MB for Kitani. The nonembedding, nonrouted weight pass rises from about 1.34 GB to 1.91 GB. With eight disjoint sets of routed experts, this totals 4.94 GB for GSQ versus 4.86 GB for Kitani. This calculation excludes KV, activations and the draft. It describes the checkpoint layout and does not measure GPU traffic or native decode throughput.

Increasing the minimum draft confidence in llama.cpp gave no coding gain on the M5 Pro. Five 96-token requests per workload at threshold 0.20 produced the same token IDs as threshold zero. At 0.40 prose fell from 59.0 to 54.3 tokens/s, and the output first diverged at the 32nd token in all five requests. The benchmark profile used the default threshold of zero.

A separate single-request comparison used the 32K serving context and a 128-token output limit. Each workload received one warm-up and three timed requests with temperature zero, seed 42, and prompt caching disabled. The table shows median end-to-end output tokens/s.

| GSQ decoding configuration | Code | Prose | Worked math |
|---|---:|---:|---:|
| Ordinary decoding | 58.1 | 58.7 | 59.0 |
| Two-token MTP | 77.0 | 54.0 | 81.3 |
| Three-token DFlash2 | 74.6 | 51.0 | 91.1 |
| Seven-token DFlash2 | 69.0 | 39.9 | 92.1 |

Both DFlash2 settings exactly matched MTP's 128 output token IDs across all nine timed requests per setting. All three speculative configurations matched ordinary decoding on math and diverged from it at token 34 on prose and token 36 on code. The GSQ experiment selected MTP for its coding performance. The DFlash2 experiment used the Q4_K_M draft GGUF with SHA-256 `63ab0927ffc83b768888c481a9a30bef86b0f8fc4b9208e43cc41e1b11881dbd`, `--spec-type draft-dflash2 --model-draft <draft.gguf>`, and `--spec-draft-n-max 3` or `7`. [Pinned draft weights](https://huggingface.co/foobarbif/incoai-Qwen4-35B-A3B-DFlash2-GGUF/tree/7e270957d5d36ccf73e4fce9814a2575bc881e23)

### Concurrent requests

For this test, a separate server used the same GGUF and two-token MTP with `--port 18084 -np 2 -c 8192 --cache-ram 0`. Each trial streamed two distinct 96-token responses, first in sequence or concurrently, alternating the order across three trials. This tests multiple simultaneous users. One interactive Pi session issues a single generation request at a time.

| Requests in flight | Median aggregate tok/s | Code, tok/s per user | Prose, tok/s per user |
|---|---:|---:|---:|
| One | 45.3 | 46.6 | 44.0 |
| Two | 63.9 | 32.0 | 32.3 |

Two requests increased median aggregate throughput by 41%. Two of the three trials improved, and one fell from 68.2 to 64.5 tok/s. All six paired responses matched in token IDs, streamed text, and stop reason. The 32K single-slot Pi configuration and the uncached 8K concurrency experiment have different prompt workloads and context settings.

### Native Metal engine

The repository's Q4M5 engine now merges eight QSA attention partitions with 64 threads per head. Each SIMD group shares partition metadata, and each thread combines four adjacent output values. A regression case covers empty partitions with NaNs in unused data. The original and optimized kernels produced bit-identical FP16 values across 24 test shapes. The change applies to the native engine serving Kitani. GSQ uses llama.cpp's Metal kernels. [NanoAttention Metal merge](https://github.com/justrach/nanoattention/blob/956bd7b95c8520f17ded64b7c5632caeb3248497/src/mega/qwen4.metal#L17504-L17567)

With all partitions populated, median GPU time per merge fell from 4.71 to 3.84 µs for one row, 4.22 to 2.78 µs for four rows, and 6.18 to 2.85 µs for eight rows. A separate Kitani DFlash2 test generated 64 tokens of Python in each run, using the original and optimized builds in ABBA order. All 12 outputs had identical token IDs. Across the four timed requests per build, median decode throughput rose from 131.2 to 134.5 tok/s (+2.6%). Individual rates overlapped.
