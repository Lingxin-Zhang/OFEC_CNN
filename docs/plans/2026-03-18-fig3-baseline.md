# Fig. 3 Baseline Reproduction Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a dedicated reproduction workflow for the Fig. 3 `pre-FEC` and `No SPR` curves with `H=1`, saving both raw data and a plot.

**Architecture:** Keep the current OFEC encoder/decoder and channel path unchanged. Add a small paper-focused simulation module and script that batch-runs SNR points, accumulates BER statistics under configurable stopping rules, and writes results to a dedicated `results/fig3_baseline/` directory.

**Tech Stack:** Python, NumPy, existing OFEC package modules, Matplotlib, pytest

---

### Task 1: Add a focused failing test for the new baseline reproduction helpers

**Files:**
- Create: `tests/test_fig3_baseline.py`
- Test: `tests/test_fig3_baseline.py`

**Step 1: Write the failing test**

- Add a test that imports the new helper module and expects:
  - a result dataclass/dict builder to expose `pre_fec_ber` and `post_fec_ber`
  - a small simulation helper to return monotonic counters and valid BER values
  - a plot writer to create a PNG from sample rows

**Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: FAIL because the module/functions do not exist yet.

**Step 3: Write minimal implementation**

- Create a helper module under `scripts/` or a nearby reusable location.
- Implement only the pieces required by the tests.

**Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: PASS

### Task 2: Implement the paper-focused reproduction script

**Files:**
- Create: `scripts/reproduce_fig3_baseline.py`
- Create: `results/fig3_baseline/.gitkeep`

**Step 1: Add CLI parsing and result pipeline**

- Parse SNR list, `H`, target BER, minimum error count, batch size, max blocks, seed, and output directory.
- Default `H=1`.

**Step 2: Implement simulation batching**

- Reuse `OFECSingleEncoder`, `OFECSingleWindowedHIHODecoder`, `modulate_16qam`, `awgn_channel`, and `demodulate_16qam_hard`.
- Accumulate `pre-FEC` and `No SPR` BER statistics per SNR point.
- Stop when `min_post_errors` is reached or `max_blocks` is hit.

**Step 3: Implement persistence and plotting**

- Save CSV and JSON summaries.
- Save a PNG plot with the two requested curves.

**Step 4: Run the focused tests**

Run: `python -m pytest tests/test_fig3_baseline.py -q`
Expected: PASS

### Task 3: Run a small local reproduction and save sample results

**Files:**
- Write: `results/fig3_baseline/fig3_baseline_sample.csv`
- Write: `results/fig3_baseline/fig3_baseline_sample.json`
- Write: `results/fig3_baseline/fig3_baseline_sample.png`

**Step 1: Execute a bounded CPU-friendly sweep**

Run a small set of SNR points in the higher-BER region with limited blocks.

**Step 2: Inspect output integrity**

- Confirm files exist.
- Confirm BER values are finite and non-negative.

**Step 3: Run verification tests**

Run:
- `python -m pytest tests/test_fig3_baseline.py -q`
- `python -m pytest tests/test_channel_pipeline.py::test_ofec_pipeline_low_snr -q`

Expected: PASS, with sample reproduction files created.
