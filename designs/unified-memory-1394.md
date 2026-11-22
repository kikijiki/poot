---
id: POOT-1394
title: "Zero-copy weights on unified-memory devices (Strix Halo): measurements, options, recommendation"
status: research
---

# Zero-copy weights on unified-memory devices

Research only; nothing in `crates/` changed. Epic POOT-1386 principles apply. Every number below was measured on this
box (AMD Ryzen AI MAX+ 395, Radeon 8060S / gfx1151, 124 GiB LPDDR5X, kernel 7.3.5, ROCm runtime 7.2.3 / TheRock 7.13)
on 2026-11-22 with the probe in `designs/unified-memory-1394/` (a standalone C program against `libhsa-runtime64`; no
poot code is involved). Another tenant (the owner's `llama-server`, 27B Q4_K_M, Vulkan) was resident and intermittently
busy on the GPU the whole time (it unloads itself when idle), so every figure is "this box, shared", and where it
perturbed a figure that is said.

## 1. Answer in one paragraph

On Strix the copy is real but it is **not a memory problem and not the load-time problem**. Today the weights exist once
(device buffer; the page cache is evicted behind the reads, POOT-1382). The copy costs about 0.07 s per GiB warm
(14.9 GiB/s, ~5 s for the 73 GiB Flash-Next Q2), while a cold load is storage-bound at 0.6 to 1.0 GiB/s (~75 to 120 s)
whatever the path. Zero-copy is nevertheless **feasible and measured**: a read-only mapping of the GGUF, pinned with
`hsa_amd_memory_lock`, is read by the GPU at the same ~205 to 213 GB/s as a coarse-pool buffer, with correct bytes, and
44 GiB of it pinned in 0.4 to 1.1 s. Its real payoff is not the 5 s: the page cache then _is_ the weights, so a restart
or a second process on the same file needs a lock (about 10 ms per GiB) instead of a cold read, and a second process
holds no second copy. That is worth building for unified-memory devices only if the guards in section 6 are met. The two
follow-ups left by POOT-1382 are already closed on master (section 5).

## 2. Today's path (read from the code)

- `poot-quant` `MappedFile`: the file is mapped `PROT_READ | MAP_PRIVATE`, but the load never touches the mapping; it
  reads with `pread` (`read_at`), so truncation is a typed error, not `SIGBUS`, and `RssFile` stays near zero
  (`stored/mapping.rs` invariants 4 and 5). Content checks (finite scales, f16 range) run on the bytes of that one read
  (`PackedPayload::read_verified`, `binder.rs` `first_past_f16_range`).
- `poot-executor` `binder.rs`: parallel `read_split` readers, `prefetch` readahead, and `evict` (`posix_fadvise
DONTNEED`) of each span after it is uploaded.
- `poot-rocm-runtime` `transfer.rs`: `upload_bytes_role_aware(Pool::Coarse)` = `ring_copy` = 4 pinned staging slots
  (`RING_SLOTS = 4`, `UPLOAD_CHUNK_BYTES = 64 MiB`), each `hsa_amd_memory_async_copy` into the coarse-pool buffer.
- The memory budget on an APU is `min(pool free, MemAvailable - 8 GiB)` (`host_memory.rs`).

Measured in-engine (`poot generate`, Qwen3-4B Q4_K_M, ROCm): device +2.69 GiB for a 2.33 GiB file (weights plus
KV/activations), host peak `RssAnon` 378 MiB: one copy, small host peak, as POOT-1382 left it.

## 3. Measurements

### 3.1 HSA pools on gfx1151 (`rocminfo`, probe `pools`)

CPU agent: FINE, EXTENDED FINE, KERNARG+FINE, COARSE (124.9 GiB each). GPU agent: COARSE (112.0 GiB), EXTENDED FINE
(112.0 GiB); no plain FINE pool on the GPU agent. The GPU pools' size is the TTM limit (`ttm.pages_limit=29360128`
pages = 112 GiB, `mem_info_gtt_total` 112 GiB). Everything is the same LPDDR5X; "pool" only selects caching and
coherence attributes.

### 3.2 Does the pool kind change kernel bandwidth? No.

One streaming-read kernel (`rd.c`: 262144 threads, 4 independent 16-byte loads in flight, XOR-folded so nothing is
elided), 8 GiB buffer, 8 timed dispatches after a warm-up, theoretical peak of the memory is 256 GB/s:

| memory the GPU reads                                  | best GB/s | mean GB/s | note                           |
| ----------------------------------------------------- | --------: | --------: | ------------------------------ |
| GPU COARSE pool (poot's weight pool)                  |     203.7 |     201.0 |                                |
| GPU EXTENDED FINE pool                                |     211.3 |     207.2 |                                |
| CPU FINE pool + `hsa_amd_agents_allow_access`         |     210.7 |     205.1 |                                |
| CPU COARSE pool + `allow_access`                      |     212.3 |     207.6 |                                |
| `malloc` + `hsa_amd_memory_lock`                      |     212.4 |     211.6 | GPU XOR == CPU XOR (verified)  |
| anonymous `mmap` + lock                               |     206.9 |     205.2 |                                |
| **GGUF file mapped `PROT_READ`, `MAP_PRIVATE`, lock** | **213.4** | **211.5** | GPU XOR == CPU XOR (verified)  |
| same, mapped `PROT_READ\|PROT_WRITE`, lock            |     206.2 |     202.8 | MemAvailable fell 8 GiB (§3.4) |

Spread between kinds (about 4%) is inside this box's run-to-run noise; there is no fine-vs-coarse effect for a
bandwidth-bound read on gfx1151. A 44 GiB mapped, locked shard of Flash-Next (`...-00002-of-00003.gguf`) read at
201 to 206 GB/s on 7 of 8 timed dispatches (the 8th, 7 GB/s, coincided with the other tenant's GPU work: `gpu_busy`
was 100%), checksum verified against the CPU. **Not measured:** latency-bound access (row gathers, atomics) and the
real kernels' access patterns (gemv with LDS routing, WMMA tiles); the claim is "streaming read parity", not "every
poot kernel is at parity".

Pointers the GPU was never given access to fault immediately and cleanly: a `malloc`ed or a file-mapped pointer passed
raw, with `HSA_XNACK=0` and `=1`, ends in `Memory access fault by GPU node-1 ... Reason: Page not present or
supervisor privilege` and the process aborts (exit 134). The code object here is not built xnack+, so HMM-style
on-demand migration (HIP managed memory, the llama.cpp HIP `GGML_CUDA_ENABLE_UNIFIED_MEMORY` route) was **not**
tested; ROCm's unified-memory page lists CDNA and RDNA1 but not gfx1151 as XNACK targets (see section 7), so an
explicit lock is the only registration route measured to work.

### 3.3 Can a mapping be pinned, and what does it cost?

`hsa_amd_memory_lock` on a read-only private file mapping succeeds (status 0) and returns an agent address.

| range (file mapped, pages cached) |   lock time | note                                           |
| --------------------------------- | ----------: | ---------------------------------------------- |
| 4 GiB                             |       23 ms |                                                |
| 8 GiB                             |    43-47 ms |                                                |
| 12 GiB                            |       77 ms |                                                |
| 16 GiB                            |  346-599 ms | the larger figure after a partly cold populate |
| 44 GiB                            | 409-1072 ms | two runs                                       |

Unlock is immediate. About 5 to 25 ms per GiB, so ~0.4 to 1.8 s extrapolated to 73 GiB. Accounting, observed around
the lock: `mem_info_gtt_used` unchanged (39.66 GiB before and after), `MemAvailable` unchanged (a locked, pinned page is
still counted as available).

**Not measured: a 73 GiB pin.** The box had 74 to 104 GiB available with the other tenant resident and the 20 GiB
guard forbids pinning that much page cache; 44 GiB (a whole 46.5 GiB shard) is the largest tried. This shell's
`RLIMIT_MEMLOCK` is `unlimited`, so a memlock limit cannot be ruled in or out from here. The whole 73 GiB across three
files must be re-run on an empty box before any claim about it.

### 3.4 Read-only vs writable mapping matters

Locking the same file mapped `PROT_READ|PROT_WRITE, MAP_PRIVATE` made `MemAvailable` fall by 8.2 GiB for an 8 GiB
range: the lock took a write-capable pin and triggered copy-on-write, i.e. a second, anonymous copy. The read-only
mapping lock cost 0 GiB. Any design must keep the mapping read-only (it already is).

### 3.5 Load paths, 12 GiB of Qwen3.8-27B-UD-Q4_K_XL into a coarse buffer

Warm page cache (probe `load`; includes everything from file bytes to bytes in the coarse buffer):

| path                                                                 |  time (s) |     GiB/s |
| -------------------------------------------------------------------- | --------: | --------: |
| poot today: `pread` into pinned slot, DMA (4 x 64 MiB ring)          | 0.80-0.82 | 14.7-14.9 |
| `memcpy` from mmap into pinned slot, DMA (4 x 16 MiB ring)           | 1.08-1.13 | 10.6-11.1 |
| lock the mapping once, one DMA copy from it (incl. 0.10-0.18 s lock) | 0.48-0.85 | 14.1-25.2 |
| **lock the mapping, no copy (§3.3)**                                 |      0.10 |       n/a |

Cold (evicted with `posix_fadvise(DONTNEED)`, btrfs zstd on dm-crypt; `dd bs=1M` of the same file: 0.60 GB/s):
`pread` ring 0.67 to 0.80 GiB/s plain, 0.94 to 1.02 with `POSIX_FADV_SEQUENTIAL`, 0.60 to 0.84 with `WILLNEED` (12 to 20 s for 12 GiB; the advice is within the noise);
mapped-lock-copy 0.61 to 0.96 GiB/s. **A cold load is storage-bound on this box and no GPU-side path changes it**;
extrapolated, the 73 GiB Flash-Next is 75 to 120 s cold and about 5 s of copy when warm. (An early warm run of a
`memcpy`-from-mmap CPU-only loop read 0.62 GiB/s because the file had not stayed cached while the other tenant
reloaded; that row was discarded and is not in the table.)

### 3.6 What llama.cpp and vLLM do (this box, and the sources I could read)

llama.cpp 1.0.0 (Vulkan build in the Nix profile), the 27B Q4_K_XL file (16.4 GiB), `llama-bench -ngl 99`, sampling
`RssAnon`/`RssFile`, GTT and `MemAvailable` at 10 Hz (coarse; the other tenant added noise):

| `-lm` mode | cold wall | warm wall | peak GTT delta (GiB, warm) | peak RssFile (MiB) |
| ---------- | --------: | --------: | -------------------------: | -----------------: |
| auto       |    10.5 s |    2.76 s |                       17.7 |                 61 |
| none       |     6.1 s |    2.85 s |                       17.2 |                 61 |
| mmap       |    12.0 s |    2.76 s |                       12.6 |             16 804 |
| dio        |     6.3 s |    8.05 s |                       28.8 |                 61 |

Conclusions that are measurements: llama.cpp also **copies** into GTT on Strix in every mode (GTT grows by about the
file size even with `mmap`, where the mapped pages are touched and `RssFile` reaches 16.8 GiB); it holds one device
copy afterwards (the owner's resident server: `RssAnon` 11.9 GiB, no GGUF mapped, ~45 GiB GTT). Its warm load of 16.4
GiB took 2.76 s all-in. So neither engine aliases the file on this box; the owner's "we still copy" is true of both.

From sources I could read (WebFetch, partial; claims marked as such by the research pass): llama.cpp's loader maps the
file by default (`LLAMA_LOAD_MODE_AUTO` implies `use_mmap`), and can alias mapped pages into a backend buffer only
when the backend reports `buffer_from_host_ptr` support (I could not confirm whether the Vulkan backend does); the
input layer (token and per-layer embedding tables) is always kept on the CPU buffer type ("very little benefit to
offloading the input layer"), which is the hosted-table behaviour poot has since POOT-1423. The llama.cpp HIP docs
offer `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` for UMA APUs and say it "hurts performance for non-integrated GPUs"; no
Strix number is published there and I did not run it. **vLLM on ROCm/APU: no source found; not claimed.**

## 4. Options

**A. Status quo** (`pread` to pinned staging, DMA, coarse pool, evict the cache). One steady-state copy; ~15 GiB/s warm;
no new contract. Costs: a 5 s warm copy, and a restart or second process re-reads the file cold (75 to 120 s) because
the cache is deliberately dropped.

**B. Allocate weights in a fine-grained or extended-fine pool and host-`memcpy`.** Rejected on the data: kernel
bandwidth is identical (§3.2), it is still a copy, and it spends the host's copy bandwidth instead of the DMA engine's.

**C. Pin and alias the mapped GGUF** (`hsa_amd_memory_lock` on the read-only mapping; the weight buffer _is_ the page
cache). Measured feasible (§3.2 to 3.4). Zero load-time copy; steady-state memory unchanged (the cache pages replace
the device buffer one for one, not added to it); warm restart and second-process load are a lock (~10 ms/GiB, ~1 s for
73 GiB) with **no second copy at all** (today a second process holds its own 73 GiB). Costs and contract changes:

1. **Pinned cache is not evictable and `MemAvailable` does not see it** (§3.3). `unified_free_bytes` must subtract the
   bytes the runtime has locked, or the 8 GiB host floor is silently gone: a safety regression if missed.
2. **The mapping contract reverses.** ADR-0103 invariant 5 keeps the load on `pread` so a truncated file is a typed
   error, not `SIGBUS`. With C the GPU reads the file's pages for the whole life of the engine; an in-place write of the
   checkpoint changes live weights (rename-replace stays safe), and what a pinned page does when the file is truncated
   was not measured. `check_unchanged` (identity re-stat) at load and at drop stays; it cannot defend the interval.
3. **Content verification is still a host pass.** `read_verified` (finite scales, f16 range) runs on the read bytes; with
   C it must run over the mapped pages (a parallel scan; at an unmeasured ~10 GiB/s it is ~7 s for 73 GiB, i.e. it could exceed
   the ~5 s warm copy it removes) or move to a GPU pass at first bind. The load-time win of C is real only with the scan
   made cheap or lazy.
4. **Only weights that bind as raw file bytes qualify** (the 1382 invariant: no transcode; GPTQ/AWQ/FP8 and anything
   `Content::Deferred` re-laid at load would not). That is a per-binding property in the planner, not per-model code.
5. Page cache only: the lock path needs a regular file whose pages the kernel can pin (btrfs with zstd worked: the cache
   holds decompressed pages). Network file systems and FUSE are out of scope and must fall back to A.
6. Discrete GPUs: unchanged (A); this is for `is_unified` devices (APU), selected by device capability, not by model.

**D. C only where it pays, A everywhere else** is the same as C with the capability gate in item 6 stated as the design,
not as an option: a single binding path with a `Weight { source: Staged | Aliased }` residency decided at bind time from
device capability, not two loaders.

## 5. The two follow-ups left by POOT-1382: both already closed on master

- **Hosting `per_layer_token_embd` (26.8 GiB).** Done by POOT-1417 (attempt, not merged), POOT-1423 and POOT-1424:
  tables are hosted by table (a sole-reader whole-weight float gather), device-computed indices go through a staged
  sync, rows are `pread` per step (`binder.rs` `hosted_table`) and the table's cache is released at load
  (`release_hosted`). Flash-Next device weights 73.44 to 46.21 GiB (`flash_next_budget.rs` asserts 46.0 to 46.5 GiB).
  On Strix, hosting costs nothing in memory (host and device are the same RAM) and keeps 26.8 GiB out of the device
  budget; the price is a random cold `pread` per hosted row until the cache warms, which llama.cpp pays too. With C,
  hosted rows could read from the same locked mapping, but no number here argues for it.
- **The activation arena.** Superseded by POOT-1433 (lifetime-based arena reuse; its outcome reports 74.40 to 18.63 GiB
  at chunk 8192). Measured today at master `22977bbf6` by running
  `flash_next_budget::the_prefill_arena_is_set_by_the_chunk_not_the_prompt` (planned on the real Flash-Next tensor
  directory, isl 8192, osl 256, PTX/RTX-PRO-6000 target, no tensor byte read; weights 46.21 GiB, state 0.32 GiB):

  | prefill chunk | activations (GiB) | total planned (GiB) |
  | ------------: | ----------------: | ------------------: |
  |          8192 |              3.43 |               50.01 |
  |          4096 |              1.83 |               48.39 |
  |          2048 |              1.03 |               47.58 |
  |          1024 |              0.62 |               47.17 |
  |           512 |              0.42 |               46.97 |
  |           256 |              0.32 |               46.87 |
  |           128 |              0.27 |               46.82 |

  So the 34.9 GiB at chunk 4096 no longer exists: it needs 1.83 GiB. Caveats: this is the plan on the PTX target, not a
  ROCm engine run (a real 20B+ checkpoint is not run locally by rule), and the 3.43 GiB at 8192 differs from POOT-1433's
  recorded 18.63 GiB; I did not find the card that explains the difference, so treat the table as the current plan and
  the 1433 figure as historical.

## 6. Recommendation

1. **Do not change the staged path to make load faster.** The warm copy is ~5 s of a 75 to 120 s cold load, and I found
   no cold-read lever: whole-file `POSIX_FADV_SEQUENTIAL` 0.94-1.02 GiB/s, `WILLNEED` (what the binder issues per span)
   0.60-0.84, no advice 0.67-0.80 GiB/s, across repeated runs with the other tenant reloading; that spread is noise
   around the storage ceiling (`dd bs=1M` 0.60 GB/s, btrfs zstd on dm-crypt).
2. **Build C (pin-and-alias, read-only mapping) for unified-memory devices, behind a capability gate, as one bind-time
   residency (`Staged | Aliased`), only after three cheap validations**, because the only kernel measured is a stream:
   (a) run the real decode kernels (gemv/LDS, WMMA prefill) on a locked mapping of a small Q4_K_M model and compare
   tokens/s and exact tokens with the staged path; (b) pin the full 73 GiB (three shards) on an otherwise empty box and
   record time, `MemAvailable`, and behaviour at `RLIMIT_MEMLOCK`; (c) read the pinned pages after truncating and after
   rename-replacing the file in a throwaway directory. If (a) shows parity, (b) fits and (c) is rename-safe, C is the
   sound architecture for UMA: one copy, shared across processes, warm restarts.
3. **Prerequisite, independent of C:** make the APU budget subtract locked bytes (§4 C item 1) and verify the content
   scan strategy (item 3) before any pin ships.
4. Keep B rejected and the follow-ups closed (section 5).

## 7. Sources and limits

- Measured: this document's tables; probe and kernel in `designs/unified-memory-1394/` (`run.sh` builds both; the
  kernel is compiled with TheRock clang, `-mcpu=gfx1151`; the tables above are the console output of `probe bw`,
  `probe pin`, `probe load`; `llama-bench` rows used `sample.sh`-style 10 Hz polling).
- Not measured: fine-vs-coarse for non-streaming kernels; a 73 GiB pin; real poot kernels on locked memory;
  xnack+/HMM and `hsa_amd_svm_attributes_set` registration; vLLM; llama.cpp's HIP unified-memory flag; ROCm engine
  arena on Strix; truncation behaviour of pinned pages.
- Read: llama.cpp build documentation (HIP/CUDA unified memory), `src/llama-model-loader.cpp` and `src/llama-model.cpp` (load
  modes, mmap aliasing gate, input layer on CPU; partial reads), ROCm HIP unified-memory page
  (<https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/unified_memory.html>:
  XNACK required, gfx1151 not in its support table). `hsa_amd_memory_lock` semantics were not found in the ROCR
  reference pages I could read; the behaviour above is observed, not documented-from.
- Probe outliers: the other tenant held the GPU at 100% for part of the session, visible as single slow reps (7 GB/s in
  one 8-rep run, 110 GB/s in another); best and per-rep figures are reported, means are not used for comparisons.
