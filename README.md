# CuTe DSL Tutorial — Curated GEMM & MoE Kernels for Blackwell

A focused, reorganized snapshot of high-performance **CuTe DSL** kernels and
documentation, extracted from three upstream repos:

- `context/CuTeDSL/` — official NVIDIA CUTLASS Python DSL examples.
- `context/quack/`   — Dao-AILab QuACK (Quirky Assortment of CuTe Kernels).
- `context/sonic-moe/` — Dao-AILab SonicMoE (MoE built on QuACK Grouped GEMMs).

Primary target hardware: **NVIDIA Blackwell (SM100 / SM103 / SM120)**.
Hopper (SM90) variants are kept where they share infrastructure with the
Blackwell path (helpful for cross-arch reference).

## Layout

| Dir | Contents | Source |
|---|---|---|
| `01_tutorials/` | Jupyter notebooks (layout algebra, TensorSSA, async pipeline, autotune, hello world, tour-to-SoL GEMM…) and a step-by-step Blackwell GEMM walkthrough (`fp16_gemm_0..6`, `nvfp4_gemm_0..1`). | CuTeDSL/notebooks, CuTeDSL/blackwell/tutorial_gemm |
| `02_gemm_basics/` | Minimal dense GEMM (Blackwell + Hopper) and the software-pipelined dense GEMM. Good entry points. | CuTeDSL/{blackwell,hopper}/dense_gemm*.py |
| `03_gemm_blackwell/` | Persistent / prefetch / dynamic-shape / α·β / SM103 dense GEMM variants and the programmatic-dependent-launch demo. | CuTeDSL/blackwell/dense_gemm_persistent*.py, etc. |
| `04_gemm_blockscaled/` | NVFP4 / MXFP block-scaled dense GEMM (persistent, prefetch, amax) plus DeepGEMM-style `blockwise_gemm/`. | CuTeDSL/blackwell/dense_blockscaled_*, blockwise_gemm/ |
| `05_gemm_grouped/` | Grouped GEMM (Blackwell, Blackwell-blockscaled, Hopper). Foundation for MoE. | CuTeDSL/{blackwell,hopper}/grouped*_gemm.py |
| `06_gemm_mixed_input/` | Mixed-input (e.g. INT4×FP16) GEMM, including grouped variants and acc-scale. | CuTeDSL/blackwell/mixed_input_gemm/ |
| `07_epilogue/` | Custom / activation / synthetic epilogues for dense GEMM. | CuTeDSL/blackwell/epilogue/ |
| `08_quack_gemm/` | QuACK GEMM stack: public API (`gemm.py`), unified `gemm_interface.py`, SM90/SM100/SM120 backends, configs, blockscaled interface, activation / dual-act / norm-act / sq-reduce / symmetric epilogues, `linear`, `mlp`, `linear_cross_entropy`. | quack/quack/gemm*.py, etc. |
| `09_quack_utils/` | Shared infra: tile scheduler, autotuner, copy/layout/pipeline utils, blockscaled / mxfp helpers, SM80/90/100 utils, fast_math, rounding, tensormap manager, varlen, ptxas/elf fixes, trace. | quack/quack/*.py (utility set) |
| `10_quack_reductions/` | Membound kernels: RMSNorm fwd/bwd, softmax fwd/bwd, cross-entropy, layer/RMS final-reduce, top-k, rotary, sort. Used as epilogue building blocks and for the SoL blogpost. | quack/quack/{rmsnorm,softmax,cross_entropy,…}.py |
| `11_sonic_moe/` | SonicMoE: `moe.py` driver, `functional/{forward,backward,reduction_over_k_gather,topk,tile_scheduler}.py`, Triton bitmatrix helper. Built on QuACK grouped GEMM. | sonic-moe/sonicmoe/ |
| `12_blogposts/` | `quack/2025-07-10-membound-sol.md` (memory-bound SoL writeup) and `sonic_moe/2026-04-22-sonicmoe-blackwell.md` (SonicMoE Blackwell design). Markdown only; figures stay in source repos. | quack/media, sonic-moe/assets |
| `13_docs/` | QuACK `AGENTS.md` (CuTe DSL conventions for coding agents) and `quack_docs/` (DSL control flow, limitations, register spilling on SM100, varlen blockscaled SF layout, ragged TMA, sm120 hw notes, repro snippets). | quack/AGENTS.md, quack/docs/ |
| `14_benchmarks/` | GEMM benchmark drivers (QuACK) and MoE benchmark drivers (SonicMoE, including `moe-cute.py`, `moe-token-rounding.py`, `bench_triton_moe.py`). | quack/benchmarks, sonic-moe/benchmarks |
| `15_misc_blackwell_kernels/` | Adjacent Blackwell kernels useful as templates: FMHA fwd/bwd, MLA fp16/fp8, Mamba2 SSD, mixed-input FMHA (decode + prefill 256/512), small reduce/rmsnorm. | CuTeDSL/blackwell/{fmha,mla,mamba2_ssd,mixed_input_fmha,reduce,rmsnorm}* |

## Suggested reading path

1. **`13_docs/quack_AGENTS.md`** + **`13_docs/quack_docs/dsl_control_flow.rst`** + **`limitations.rst`** — DSL programming model rules.
2. **`01_tutorials/notebooks/hello_world.ipynb` → `cute_layout_algebra.ipynb` → `tensor.ipynb` → `tensorssa.ipynb` → `async_pipeline.ipynb` → `tour_to_sol_gemm.ipynb`**.
3. **`01_tutorials/blackwell_gemm_walkthrough/fp16_gemm_0.py … fp16_gemm_6.py`** — incremental Blackwell GEMM optimization steps; then the `nvfp4_gemm_*` pair.
4. **`02_gemm_basics/dense_gemm.py`** → **`03_gemm_blackwell/dense_gemm_persistent.py`** → **`..._prefetch.py`** → **`..._dynamic.py`**.
5. **`04_gemm_blockscaled/`** for NVFP4 / MXFP recipes; consult `13_docs/quack_docs/varlen_blockscaled_sf_layout.md` and `register_spilling_sm100.md`.
6. **`05_gemm_grouped/blackwell_grouped_gemm.py`** + **`08_quack_gemm/gemm_sm100.py`** + **`gemm_interface.py`** for production-grade grouped GEMM.
7. **`11_sonic_moe/moe.py`** + **`functional/forward.py` / `backward.py`** — full MoE forward/backward built on grouped GEMM + epilogue fusion.
8. **`12_blogposts/quack/2025-07-10-membound-sol.md`** for membound SoL methodology; **`12_blogposts/sonic_moe/2026-04-22-sonicmoe-blackwell.md`** for the SonicMoE Blackwell story.

## Notes

- Files are **copies, not symlinks**, so this folder is self-contained but
  diverges from upstream once those repos update. Re-sync by re-running the
  copy script that produced this directory.
- Large media (PNG/SVG figures, `sonic-moe/assets/*.png`, `quack/media/*.png`)
  is intentionally **not** included — see the source repos for the rendered
  blog figures.
- Hopper-only kernels and unrelated arches (Ampere, JAX bindings, distributed,
  experimental) are not pulled in; the focus here is Blackwell GEMM/MoE.
- Licenses follow the upstream repos: CuTeDSL examples are NVIDIA BSD-3-Clause,
  QuACK is BSD-3-Clause, SonicMoE is BSD-3-Clause. See each source repo's
  `LICENSE` for the authoritative text.
# cute_dsl_tutorials
