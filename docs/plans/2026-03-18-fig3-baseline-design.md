# Fig. 3 Baseline Reproduction Design

**Goal:** Reproduce the `pre-FEC` and `No SPR` curves from Fig. 3 of the OFEC error-floor paper using the existing single-lane OFEC pipeline, with `H=1` and no CNN/refiner involvement.

**Scope:** This design only covers the two baseline curves needed for early validation. It does not attempt to implement Rapp's SPR or the paper's three-stage SPR.

**Key Mapping to the Paper**

- `pre-FEC` means the BER after 16QAM modulation, AWGN, and hard demodulation, before OFEC decoding.
- `No SPR` means the BER after the existing OFEC hard-decision decoder with no SPR logic enabled.
- The decoder configuration is fixed to `H=1`, matching the user's requested baseline reproduction.

**Implementation Approach**

- Add a dedicated script under `scripts/` for paper-oriented reproduction rather than extending the existing SNR sweep utility.
- Reuse the current OFEC encoder, 16QAM/AWGN channel, and `OFECSingleWindowedHIHODecoder`.
- Add stop conditions that allow quick CPU runs in the high-BER region while preserving the ability to later push toward `1e-12` by increasing limits on stronger hardware.
- Save both raw numeric results and a plot under `results/fig3_baseline/`.

**Outputs**

- A CSV file with per-SNR statistics.
- A JSON file with the same results and run metadata.
- A PNG plot containing the `pre-FEC` and `No SPR` curves.

**Run-Time Controls**

- `--snr-list`: explicit SNR points to evaluate.
- `--h`: exposed but defaulted to `1`; this baseline reproduction will use `1`.
- `--target-post-ber`: target floor depth for later GPU runs.
- `--min-post-errors`: lower bound on observed post-FEC errors before considering a point sufficiently sampled.
- `--max-blocks`: hard compute cap per SNR point.
- `--batch-blocks`: batch size for incremental simulation.
- `--seed`: deterministic random seed.

**Validation Plan**

- Add a focused test file for the new script/library helpers.
- Verify the script produces structured outputs and a plot.
- Run a small local sweep for the first few SNR points where `post-FEC BER > 1e-5`.

**Non-Goals**

- No CNN-related changes.
- No decoder behavior changes beyond wrapping the existing `H=1` no-SPR path.
- No claim of matching the paper's deepest error-floor points on the current CPU-only machine.
