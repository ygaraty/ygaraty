# Single-worker Metal inference on Apple M5, MTP off

Qwen4 IQ2_S generated 40.35 tok/s on the primes prompt versus 43.68 tok/s for llama.cpp. All four models matched all 16 greedy tokens on that prompt. On the shipping archive, Qwen4 diverged at the fourth generated token in every trial. The other three models matched every token.

Each cell gives **Ygaraty / llama.cpp**. The primes prompt contained 33 tokens and the archive contained 1,058. Both engines received identical input IDs for each trial, with the same IDs across all four models.

| Checkpoint | Prompt | TTFT (s) | Prompt tok/s | Decode tok/s | Greedy parity |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B IQ2_S | primes | 0.40 / 0.14 | 83.08 / 233.71 | 40.35 / 43.68 | 16/16 |
| Qwen4-35B-A3B IQ2_S | archive | 13.02 / 1.47 | 81.28 / 718.59 | 33.58 / 43.02 | first difference 4 |
| Qwen3.5-0.8B Q4_K_M | primes | 0.11 / 0.02 | 293.29 / 1368.71 | 159.82 / 168.82 | 16/16 |
| Qwen3.5-0.8B Q4_K_M | archive | 5.04 / 0.22 | 209.82 / 4747.35 | 93.58 / 168.24 | 16/16 |
| S5-nano Q4_K_M | primes | 0.84 / 0.10 | 39.09 / 343.26 | 40.05 / 41.86 | 16/16 |
| S5-nano Q4_K_M | archive | 29.23 / 1.04 | 36.20 / 1016.28 | 32.53 / 41.52 | 16/16 |
| Qwen3.5-9B Q4_K_M | primes | 1.62 / 0.18 | 20.39 / 185.21 | 21.96 / 23.24 | 16/16 |
| Qwen3.5-9B Q4_K_M | archive | 51.26 / 1.90 | 20.64 / 555.70 | 19.42 / 23.10 | 16/16 |

The [subsequent 9B prefill experiment](qwen35-9b-batched-prefill-metal.md) compares batched projections with a fresh serial baseline on both prompts.

## Method

One 24 GiB Apple M5, 2,048-token context, greedy sampling, one sequence, 16 generated IDs, and no MTP or speculative drafter. Both prompts ran once as warm-up and twice for measurement, always primes then archive. Each cell is the median of the two measured values. Prefix reuse was disabled. The long prompt contains 64 numbered shipping records and a request for five next steps. The [machine-readable record](evidence/correctness/four-model-m5-native-llama.json) includes the texts, input IDs, generated IDs, individual timings, source identities and weight hashes.

TTFT starts with a loaded model and ends at the first greedy token. Effective prompt throughput divides the input length by TTFT. Decode throughput divides the 15 subsequent tokens by their elapsed time. Model loading, tokenization and client network time are outside these intervals. Every reference run used llama.cpp Metal build 7a7142b with a fresh context and a prompt batch limit of 512.

Qwen4 used the public launch coordinator on M5 loopback and one native Metal contributor covering all 40 layers. Its timers include coordinator-to-worker dispatch. The main weights were GSQ-RCO IQ2_S and the shared n-gram tensor was IQ4_NL. Both engines used the same two verified GGUF shards with the n-gram table on CPU. The temporary reference-compatible n-gram shard was assembled from the installed tensor and matched the published file digest. On 0.8B, S5-nano and 9B the native worker used standalone format-2 replay with unfused Q4_K_M Tape images, one fresh process per request. 0.8B used four-token prefill. The other two used serial prefill. These three timers measure executor time and include first-use kernel work during the prompt. Two repeats characterize these runs; they give no estimate of production tail latency.

## Limits of the comparison

For the Qwen4 archive, the first three IDs agreed; Ygaraty chose 7189 and llama.cpp chose 11268 at position four in the warm-up and both measured trials. From this point the decoders consumed different histories. The reported rates measure each actual continuation. The experiment did not isolate the first numerical operation responsible.

On the short prompt the four native paths delivered 92–96% of llama.cpp decode throughput. Prompt ingestion showed a larger gap, particularly on the archive. For example, 9B generated 19.42 versus 23.10 tok/s there, while its time to first token was 51.26 versus 1.90 seconds. This trial uses 2,048 context positions and MTP off. The previously reported 44.9 Qwen4 tok/s used MTP K=1.
