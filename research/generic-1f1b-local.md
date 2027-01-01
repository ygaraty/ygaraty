# Generic ShapeTape 1F1B Pipeline & DiLoCo on the 60.46M EN→PT-BR Translator (Local 3-GPU LAN vs. Remote MI300X)

**Date:** 2027-01-01  
**Branch:** `feat/generic-1f1b-pipeline`  
**Recipe:** [`recipes/translator_en_pt_60m.json`](../recipes/translator_en_pt_60m.json) (`60,456,960` params, `6L` Encoder + `6L` Decoder, `D=512`, `FFN=2048`, `H=8`, `V=32,000`, 3-way tied `tok_emb`/`lm_head`, `label_smoothing=0.1`, native GPU hybrid **Muon + AdamW**, `weight_decay=0.01`, `clip_norm=1.0`, `12,288` target tokens per global step).  
**Remote Cloud Baseline:** `v3-32k` Muon S1+S2 on AMD MI300X (`64,000` global steps = `786.43M` target tokens, `4h 36m`, `45.20` FLORES-200 BLEU-4 matching Argos Translate, `\$11.92` MI300X-eq at `\$2.59/hr`).

---

## 1. Local 3-GPU Heterogeneous Cluster

| Host | LAN IP | GPU / Backend | Measured 60.46M Single-GPU Speed |
| :--- | :--- | :--- | ---: |
| **Apple M5** | `192.168.2.119` | Apple M5 (`metal`, unified) | **936.5** target tok/s (`1.093 s` / micro-step) |
| **AMD Linux** | `192.168.2.120` | AMD Radeon 680M (`vulkan`, `2.3 GiB` avail VRAM) | **476.7** target tok/s (`2.148 s` / micro-step) |
| **Apple M1** | `192.168.2.111` | Apple M1 (`metal`, unified) | **280.0** target tok/s (`3.657 s` / micro-step) |
| **3-GPU Raw Compute Sum** | Wi-Fi LAN | Metal + Vulkan + Metal | **1,693.2** target tok/s (`28.0×` slower than 1× MI300X) |

---

## 2. Live 60.46M Translator Measurements vs. Remote MI300X

Every local run below executed the exact declarative [`recipes/translator_en_pt_60m.json`](../recipes/translator_en_pt_60m.json) recipe (`micro_batch=8, seq_len=128`; 12 microbatches = `96 pairs = 12,288 target tokens/step`, matching MI300X's per-step token budget) with native on-GPU Muon + AdamW and zero PyTorch.

| Setup | Split / Schedule | Arena VRAM / GPU | Live Wall (36.9k–73.7k tok) | Live Throughput (target tok/s) | Wire / Sync | Loss Parity vs 1× M5 | Projected Time for 64k Steps (`786.4M` tok) | Cloud Spend |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | ---: | ---: |
| **Remote AMD MI300X (Ref)** | 1× MI300X (`hip` BF16) | HBM3 | `4h 36m` (full 64k run) | **47,400** | 0% | Reference (`45.20` BLEU) | **4h 36m** (`1.0×`) | **\$11.92** |
| **1× Apple M5 (Local)** | 1-stage (`metal`, real text) | `2,146 MB` | `39.19 s` (3 steps) | **940.6** | `0 MB` (0%) | `10.4263 → 9.2476 → 8.2724` | **232.3 h** (`9.7 days`, `50.4×`) | **\$0.00** |
| **3-Stage 1F1B (`f32le` chain)** | `M5→AMD→M1` (`7,3,2`, `f16le` acts) | `1,248 / 441 / 1,059 MB` | `86.78 s` (3 steps) | **424.8** | AMD `519.0 MB`, S0 `259.5 MB` | `8.4e-5` max diff (`--synthetic`) | **514.2 h** (`21.4 days`, `111.6×`) | **\$0.00** |
| **3-Stage 1F1B (`f16le` chain)** | `M5→AMD→M1` (`7,3,2`, `f16le` all) | `1,248 / 441 / 1,059 MB` | `64.85 s` (3 steps, **1.34×**) | **568.5** | AMD `331.5 MB`, S0 `165.8 MB` | `7.3e-5` max diff (`--synthetic`) | **384.3 h** (`16.0 days`, `83.4×`) | **\$0.00** |
| **3-Stage 1F1B (1-hop shortcut)** | `M5→AMD→M1` (`7,3,2`, `--synthetic`) | `1,248 / 441 / 1,059 MB` | `53.66 s` (3 steps, **1.62×**) | **687.0** | AMD **`144.0 MB`**, S0 `165.8 MB` | `7.2e-5` max diff (`--synthetic`) | **318.0 h** (`13.2 days`, `69.1×`) | **\$0.00** |
| **3-Stage 1F1B (Sparse + 1-hop)** | `M5→AMD→M1` (`7,3,2`, `--corpus docs`) | **`1,248 / 441 / 1,059 MB`** | **`48.17 s`** (3 steps, **`1.80×`**) | **`765.4`** *(S2: `772.2`)* | AMD **`144.0 MB`** (`3.6×`↓), S0 **`78.8 MB`** (**`7.21%`** rows) | **`10.4263 → 9.2476 → 8.2725` (`4.1e-5`!!)** | **285.4 h** (`11.9 days`, `62.0×`) | **\$0.00** |
| **3-GPU Raw-TCP DiLoCo** | `M5(16)+AMD(12)+M1(8)`, `f16le` | Full replica / GPU | `104.28 s` (2 rounds, 73.7k tok) | **707.0** | `230.6 MB`/w (`43.9%` sync at short `H`) | `val_loss: 10.8613 → 10.5246` | **309.0 h** (`12.9 days`) | **\$0.00** |
| **3-GPU DiLoCo (proj. `H=160/80/48`)** | Same cluster, standard `H` (~198 s/rd) | Full replica / GPU | — *(extrapolated from measured GPU + sync)* | **~1,493** | ~11% sync | — | **~146 h** (`~6.1 days`, **`31.7×`**, **1.60× > 1×M5**) | **\$0.00** |

---

## 3. What the Real Hardware Run Proved & Uncovered

1. **Exact Cross-Backend Numerical Parity (`4.1e-5`) on Real Text + Complex Modern Recipe:**
   - Splitting the 60.46M Encoder-Decoder Muon translator (`6L` Enc + `6L` Dec, multi-hop `enc_out` skip tensor `v68`, 3-way tied `tok_emb`, global L2 gradient clipping `clip_norm=1.0`, `label_smoothing=0.1`) across **Apple M5 Metal → AMD 680M Vulkan → Apple M1 Metal** on `--corpus docs` reproduced the 1-stage M5 Metal loss curve (`10.426278 → 9.247572 → 8.272414` vs. `10.426284 → 9.247580 → 8.272455`) to **`4.1e-5` max abs diff** over `f16le` Wi-Fi TCP with sparse active-row tied-embedding packing.
2. **4.86× VRAM Reduction on the Memory-Constrained GPU:**
   - With `--layer-split 7,3,2`, AMD Radeon 680M (Stage 1) held only **12.59M params (`441.29 MB` GPU arena)** — zero `32k` vocabulary table and zero `(BT, 32k)` logits — fitting comfortably inside its `2.3 GiB` VRAM while M5 used `1,248 MB` and M1 used `1,059 MB` (vs. `2,146 MB` single-GPU).
3. **Sparse Active-Row Tied-Embedding Sync + 1-Hop Endpoint Shortcut (`1.80×` Faster, `13.8×` Smaller Stage 0 Embedding Sync):**
   - For tied weights owned only by Stage 0 and Stage $S-1$ (like `tok_emb` / `lm_head`), `open_pipeline_channels_rendezvous(include_tied_shortcut=True)` opens a direct 1-hop channel between Stage 0 and Stage $S-1$, removing tied-gradient traffic from intermediate stages completely (**AMD traffic fell `519.0 MB → 144.0 MB`, `3.60×` less**).
   - `_send_sparse_or_dense()` automatically detects 2D gradient tensors with `< 50%` non-zero rows and transmits only exact `f32le` row indices + `wire_dtype` active rows. On real text (`--corpus docs`), Stage 0 sent only **`6,925 / 96,000` rows (`7.21%` density)** over 3 steps — cutting Stage 0's tied-gradient upload from `93.75 MiB → 6.79 MiB` (**`13.8×` smaller**), total Stage 0 `bytes_sent_mb` from `165.8 MB → 78.8 MB`, and 3-stage wall time from **`86.78 s → 48.17 s` (`1.80×` faster, `765.4` tok/s = `81.4%` of single-GPU M5 speed while cutting AMD VRAM `4.86×`)**.
   - Note: uniform random `--synthetic` IDs touch `53.6%` of `32k` rows across 24,576 tokens/step and automatically fall back to dense (still gaining `1.62×` from the 1-hop shortcut alone).
4. **Zero-Config Firewall-Safe Rendezvous:**
   - Live testing immediately caught Linux `ufw` blocking inbound ephemeral ports on AMD. Upgrading `open_pipeline_channels_rendezvous()` to **even-listens / odd-connects** (Stage 0 M5 and Stage 2 M1 listen; Stage 1 AMD only dials outbound) made `--rendezvous` connect cleanly on the first try with zero firewall changes.
5. **1F1B vs. DiLoCo on Wi-Fi:**
   - On a 60.46M model that *does* fit on M5 (`2.15 GB`), **DiLoCo at standard `H` (`~1,493 tok/s`, ~6.1 days)** beats **1F1B (`765.4 tok/s`, ~11.9 days)** by **1.95×** because DiLoCo amortizes Wi-Fi sync over `H` local steps.
   - For **models >2.3 GB** that OOM a single consumer GPU (e.g., 160M–1B+ models or long contexts), 1F1B makes training *possible* on pooled laptops where DiLoCo cannot run at all — and with sparse tied sync + 1-hop shortcut, 1F1B now runs at `>81%` of single-GPU M5 speed over plain Wi-Fi.
   - Next natural roadmap step: **Zero-Bubble (`ZB-H1`)** to overlap Stage 1/2 idle bubbles with `W` (weight-gradient) compute, and **Hybrid PP × DiLoCo** (multiple 1F1B islands synced via DiLoCo).

---

## 4. Reproduction Commands

```sh
# 1. Single-GPU Apple M5 baseline (1-stage)
PYTHONPATH=. python -m ygaraty.training --recipe recipes/translator_en_pt_60m.json \
  --distribution pipeline --stage 0 --num-stages 1 --steps 3 --microbatches 12 --synthetic --backend auto

# 2. 3-stage generic ShapeTape 1F1B (M5 Metal -> AMD 680M Vulkan -> M1 Metal)
# On M5 (Stage 0, rendezvous leader):
PYTHONPATH=. python -m ygaraty.training --recipe recipes/translator_en_pt_60m.json \
  --distribution pipeline --stage 0 --num-stages 3 --layer-split 7,3,2 \
  --rendezvous-port 19852 --steps 3 --microbatches 12 --wire-dtype f16le --synthetic --backend auto
# On AMD 680M (Stage 1, outbound-only):
PYTHONPATH=. python -m ygaraty.training --recipe recipes/translator_en_pt_60m.json \
  --distribution pipeline --stage 1 --num-stages 3 --layer-split 7,3,2 \
  --rendezvous 192.168.2.119:19852 --steps 3 --microbatches 12 --wire-dtype f16le --synthetic --backend auto
# On Apple M1 (Stage 2):
PYTHONPATH=. python -m ygaraty.training --recipe recipes/translator_en_pt_60m.json \
  --distribution pipeline --stage 2 --num-stages 3 --layer-split 7,3,2 \
  --rendezvous 192.168.2.119:19852 --steps 3 --microbatches 12 --wire-dtype f16le --synthetic --backend auto

# 3. 3-GPU raw-TCP YGT1 DiLoCo (M5 + AMD 680M + M1)
# On M5 (coordinator + worker 0):
PYTHONPATH=. python -m ygaraty.training --recipe recipes/translator_en_pt_60m.json \
  --distribution diloco --host 0.0.0.0 --port 19860 --workers 3 --rounds 2 --local-steps 16 --wire-dtype f16le --synthetic
# On AMD 680M & M1:
PYTHONPATH=. python -m ygaraty.training --recipe recipes/translator_en_pt_60m.json \
  --distribution diloco --worker --host 192.168.2.119 --port 19860 --local-steps 12 --wire-dtype f16le
```
