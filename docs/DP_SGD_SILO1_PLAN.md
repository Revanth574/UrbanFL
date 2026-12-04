# Record-level DP-SGD for Silo 1: design (plan only, not run)

Status, 2026-12-05: **design for review. No code and no runs yet.** The client-level DP-FedAvg already in the paper
protects whole events, but with 10 clients any useful noise leaves ε large. This design protects **individual
tweets**, the natural unit for the people who wrote them, inside each agency's own training.

## 1. Privacy unit and threat model

- **Unit:** one labelled tweet, i.e. one record of one client.
- **Adjacent datasets:** one client's training set with or without one record.
- **Adversary:** the aggregation server, every other client, and anyone who obtains a released model. All of them
  may see every update a client sends, in every round.
- **Guarantee:** each client runs DP-SGD locally, so every update it sends is (ε_c, δ)-DP with respect to its own
  records. Aggregation and the released models are post-processing, so the guarantee carries over to them.
- **Reporting:** a separate ε_c per client, because clients differ in size and number of steps. The headline is the
  **maximum over clients**, with the per-client values listed.
- **δ:** 1e-5, below 1 / (largest client training set), stated with every ε.

## 2. Mechanism (per client, per local step)

1. **Sampling:** Poisson sampling of the client's training records with rate q_c = B / n_c, where B is the expected
   batch size and n_c the client's training-set size. This is the sampling the accountant assumes.
2. **Clipping:** each per-sample gradient is clipped to L2 norm C (flat clipping over all parameters of the MLP head).
3. **Noise:** Gaussian noise with standard deviation σ·C is added to the sum, which is divided by the expected batch
   size B.
4. **Step:** an SGD step with the same learning-rate rule as the non-private runs.
5. **Accounting:** one **RDP accountant per client** (`opacus.accountants.RDPAccountant`, CLAUDE.md rule 3), stepped
   once per local step with (σ, q_c). It persists across all rounds, and ε_c = `accountant.get_epsilon(δ)` at the
   end.
   - Opacus 1.6's `PrivacyEngine` defaults to the PRV accountant, so RDP is requested explicitly.
   - Rebuilding a `PrivacyEngine` every round would reset the accountant, so the accountant is held by the client
     and stepped explicitly.

**Implementation.** A new `src/fl/dp_sgd.py`:
- **Local training:** `local_train_dp(...)` is a drop-in for `local_train`, used by `run_fl` when `dp_sgd=...` is
  set. It computes per-sample gradients with Opacus' `GradSampleModule` and clips and noises them with
  `DPOptimizer` (σ, C, `expected_batch_size=B`). Poisson sampling uses the client's own generator, so runs stay
  seeded and reproducible.
- **Accountant:** a `ClientRecordAccountant` holding one `RDPAccountant` per client.
- **Model:** the MLP head is small, so per-sample gradients are cheap on CPU.

## 3. What stays outside the guarantee (stated, not hidden)

- **Learning rate and clip C:** taken from the non-private sweeps, as for client-level DP.
- **Class weights:** the non-private runs use label counts, which are data-dependent.
  - **Primary design:** **uniform** class weights for the DP runs, which keeps them inside the guarantee.
  - **Variant:** weights from Gaussian-noised label counts, whose cost is added to the same accountant. It is
    reported only if it changes conclusions.
- **Checkpoint selection on validation loss:** it reads private validation data. The **final-round model** is the
  primary result, as in the client-level DP section; the validation-selected checkpoint is secondary and marked
  outside ε.
- **Hyper-parameter search over σ and C:** it is itself not private. Only the pre-registered grid below is run, and
  every configuration is reported.

## 4. Experiments (pre-registered grid)

- **Methods:**
  - DP-FedAvg-SGD: record-level, all 10 clients, E = 1, the same rounds as non-private FedAvg.
  - DP local-only: each client alone, same mechanism.
  - DP centralized: pooled data, one accountant, q = B / n_pooled.
  - All are compared against their non-private counterparts.
- **Grid:**
  - σ ∈ {0.6, 1.0, 1.5} and C ∈ {0.1, 1.0}.
  - B as in the non-private runs.
  - 5 split seeds.
- **Reporting per configuration:**
  - ε per client (max and per client) and ε for centralized;
  - pooled macro-F1 (primary) and client-mean D4 (secondary), mean ± std over seeds;
  - the fraction of per-sample gradients clipped;
  - paired differences against the non-private run.
- **Privacy-utility figure:** pooled macro-F1 against ε_max, with a reference line for the client-level DP results.
- **Unseen-disaster test:** the best configuration at ε_max ≤ 8 is re-run leave-one-event-out, as for the
  non-private models.

## 5. Checks before any result is reported

- **Accountant:** for a single client with fixed (σ, q, steps), the ε from the per-client accountant equals Opacus'
  own accountant run on the same history (unit test).
- **Clipping:** every per-sample gradient norm after clipping is ≤ C (unit test on a toy batch).
- **Sampling:** the realised batch sizes average B (unit test).
- **No leakage:** no update leaves a client before noise is added, enforced by the code path (test with a spy
  aggregator).
- **Reproducibility:** fixed thread count (default 4) and seeds; a run repeated from the same commit is identical.

## 6. Cost and order

- **Compute:** CPU only, a few times the non-private FL cost (per-sample gradients on a 100k-parameter head).
- **Order:** it runs after phase B's heavy jobs, one job at a time.
- **Sequence:** (1) code and tests; (2) a smoke run on one seed; (3) the grid; (4) the paper subsection under
  Silo 1.

## 7. Open choices for review

1. Uniform class weights (primary) vs noisy counts, as above.
2. Whether to also run **user-level** DP (one Twitter user's tweets as the unit). Tweet author IDs are not in the
   labelled set, so this is likely infeasible; proposed: no.
3. Whether to combine record-level with client-level DP in one run (both guarantees at once). Proposed: no, report
   them separately.
