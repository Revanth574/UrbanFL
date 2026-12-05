# Silo 1: federated classification of crisis tweets

*Draft section for the journal paper (target: IEEE Access). Every number below is filled in by
`experiments/paper_numbers.py` from the results JSON at the freeze tag; see `docs/paper/numbers.json` for the source
file of each value.*

## Methods

**Task and data.** Each tweet is assigned one of 9 humanitarian information categories (CrisisNLP crowd-labelled
set). Federation happens across disaster events: each event is one client, standing for the agency that holds its
data.
- **Cleaning:** {{s1.raw_rows}} raw labelled tweets.
  - The two epidemic events ({{s1.excluded_events}}) are excluded: they use a disease-specific label set that does
    not overlap the humanitarian categories.
  - Exact duplicates are removed ({{s1.dup_removed}} rows).
  - Events below {{s1.min_client_rows}} rows would be dropped (none were).
- **Result:** {{s1.final_rows}} tweets in {{s1.n_clients}} clients.
- **Splits:** each client is split 70 / 15 / 15 into train / validation / test, stratified by class, with the split
  seed varied over {{s1.seeds}} seeds.
- **Privacy of the data:** the tweet texts stay outside the repository under the data provider's terms. Only tweet
  IDs and labels are versioned, and a test fails if any text is ever tracked.

**Model.**
- **Encoder:** tweets are encoded once by a frozen multilingual sentence encoder ({{s1.encoder}}). The embeddings
  are cached; every run records the SHA-256 of the cache it used.
- **Classifier:** an MLP head (one hidden layer of {{s1.hidden}} units, dropout 0.2; {{s1.n_params}} parameters)
  with class-weighted cross-entropy.
- **Federation:** only this head is federated, so a round moves {{s1.mb_per_round}} MB (all 10 clients, down and up).

**Methods compared.**
- **Lower bound:** local-only (each client trains alone).
- **Upper bound:** centralized (all training data pooled), both with matched SGD and with a stronger AdamW recipe.
- **Federated:** FedAvg and FedProx (μ ∈ {0.001, 0.01, 0.1}) over all clients, then FedAvg followed by per-client
  fine-tuning (FT, at most 1 or 2 local epochs, chosen on each client's own validation loss).
- **Training:** SGD, batch {{s1.batch}}. Learning rates come from a validation-loss sweep on split seed 0 and never
  look at test data.
- **Checkpoint selection:** the round or epoch with the lowest (federated) validation loss.
- **Headline configuration:** the FedAvg / FedProx configuration with the {{s1.headline_selection}}.

**Metrics.**
- **Primary:** pooled test macro-F1 over all clients' test sets, because the classes are imbalanced.
- **Secondary:** the client-mean macro-F1 over the 4 most frequent classes (D4).
- **Uncertainty:** results are mean ± sample std over split seeds; comparisons are paired over seeds (or over events
  for the unseen-event test), with a 95% CI.
- **Significance:** a difference is called significant only if its Holm-adjusted p across all
  {{stats.n_comparisons}} comparisons in the Silo 1 and Silo 2 sections is below 0.05. Every table gives the raw p
  and that p; the within-family Holm values are in the supplement (`docs/paper/STATS_RULES.md`).

**Unseen disasters.** Leave-one-event-out: each event in turn is held out, the model is trained on the other 9, and
all of the held-out event's tweets are scored. Local-only is scored as the mean over the 9 source events' models.
Learning rates are either shared (from the in-distribution sweep) or chosen per fold on the 9 training events'
validation loss.

**Client-level differential privacy.**
- **Algorithm:** DP-FedAvg (McMahan et al.) with Poisson client sampling (rate q), whole-update clipping to norm C,
  and Gaussian noise with multiplier z, for {{s1.dp.rounds}} rounds.
- **Accounting:** ε comes from Opacus' RDP accountant at δ = {{s1.dp.delta}}.
- **Privacy unit:** one client, i.e. a whole disaster event.
- **Grid:** {{s1.dp.n_configs}} configurations, including no-noise references.
- **Clip calibration:** the calibrated clip is the median client update norm of a non-private run. Like the lr, it is
  tuned outside the privacy guarantee, which is stated rather than hidden.

**Operator view.**
- **Actionable classes:** a response coordinator cares about {{s1.op.actionable}}; donation offers are reported
  separately.
- **Triage measures:** triage recall (actionable tweets predicted as some actionable class) and triage precision.
- **precision@k:** within each event, tweets are ranked by the summed probability of the actionable classes, ties
  broken by tweet ID; precision@k is reported with its base rate and lift.

**Reproducibility.**
- **Records:** every run writes its git commit, seed, full configuration, split sizes, embedding-cache hash, torch
  version and CPU thread count.
- **Reruns:** all Silo 1 runs were re-executed on the canonical embedding cache at the thread counts of the
  originals. {{s1.rerun.exact}} runs reproduced bit for bit.
- **Archive:** {{s1.rerun.archived}} runs that had used a non-canonical cache were archived and replaced; the
  conclusion-change audit found {{s1.rerun.changes}} changes, none in a headline result
  (`docs/SILO1_RERUN_REPORT.md`).

## Results

**In-distribution (Table S1-1, Fig. a).**

{{table.s1_main}}

† best FedProx μ selected by test macro-F1: appendix only.

- **Against local-only:** FedAvg (E = 1) improves pooled macro-F1 by
  {{cmp.s1_seen.fedavg_E1_minus_local_only.d}} (95% CI {{cmp.s1_seen.fedavg_E1_minus_local_only.ci}}; raw p
  {{cmp.s1_seen.fedavg_E1_minus_local_only.p}}, Holm p {{cmp.s1_seen.fedavg_E1_minus_local_only.ph}}), and by
  {{cmp.s1_seen.fedavg_E1_minus_local_only_adamw.d}} against the stronger AdamW local-only reference (95% CI
  {{cmp.s1_seen.fedavg_E1_minus_local_only_adamw.ci}}; Holm p {{cmp.s1_seen.fedavg_E1_minus_local_only_adamw.ph}}).
  Both are significant.
- **Against centralized:** the gap is {{cmp.s1_seen.fedavg_E1_minus_centralized.d}} (95% CI
  {{cmp.s1_seen.fedavg_E1_minus_centralized.ci}}; raw p {{cmp.s1_seen.fedavg_E1_minus_centralized.p}}, Holm p
  {{cmp.s1_seen.fedavg_E1_minus_centralized.ph}}). It is not significant and the interval is narrow, so FedAvg is
  on par with pooling the data.
- **Variants:** FedProx adds nothing at the selected μ. Local fine-tuning after FedAvg gives the highest mean pooled
  scores, {{s1.f1.ft1_fedavg_E1}} and {{s1.f1.ft2_fedavg_E1}}, with on average {{s1.ft_clients.ft1}} and
  {{s1.ft_clients.ft2}} of 10 clients choosing to fine-tune. This was not tested against FedAvg, so it is
  descriptive.
- **Figures:** Fig. c shows the per-client picture, Fig. d the non-IID label distributions, and Fig. b convergence.

**Unseen disasters (Table S1-2).**

{{table.s1_unseen}}

{{table.fam.s1_unseen_events}}

- **Against local-only:** on events never seen in training, the federated model beats the local-only models by
  {{cmp.s1_unseen_seeds.fedavg_E1_minus_local_only.d}} pooled macro-F1 (95% CI
  {{cmp.s1_unseen_seeds.fedavg_E1_minus_local_only.ci}}; Holm p {{cmp.s1_unseen_seeds.fedavg_E1_minus_local_only.ph}};
  significant).
- **Against centralized:** FedAvg is on par with or slightly above centralized training.
  - Pooled over the held-out events, the difference is {{cmp.s1_unseen_seeds.fedavg_E1_minus_centralized.d}}
    (95% CI {{cmp.s1_unseen_seeds.fedavg_E1_minus_centralized.ci}}; Holm p
    {{cmp.s1_unseen_seeds.fedavg_E1_minus_centralized.ph}}). It is significant but small.
  - Event by event, FedAvg is ahead on {{s1.unseen.events_wl}} events (wins/losses; mean
    {{cmp.s1_unseen_events.fedavg_E1_minus_centralized.d}}, 95% CI {{cmp.s1_unseen_events.fedavg_E1_minus_centralized.ci}};
    Wilcoxon raw p {{cmp.s1_unseen_events.fedavg_E1_minus_centralized.p}}, Holm p
    {{cmp.s1_unseen_events.fedavg_E1_minus_centralized.ph}}). This is significant within its family, but not after
    correction across all comparisons.
- **Per event:** only {{s1.unseen.clear_fedavg}} events show a difference beyond seed noise in FedAvg's favour (and
  {{s1.unseen.clear_central}} in centralized's), so the pre-stated verdict is "{{s1.unseen.verdict}}".
- **Per-fold learning rates:** the picture is the same. FedAvg − centralized is
  {{cmp.s1_unseen_pf_seeds.fedavg_E1_minus_centralized.d}} (95% CI
  {{cmp.s1_unseen_pf_seeds.fedavg_E1_minus_centralized.ci}}; Holm p
  {{cmp.s1_unseen_pf_seeds.fedavg_E1_minus_centralized.ph}}), significant within its family but not after
  correction across all comparisons; verdict "{{s1.unseen_pf.verdict}}".

**Client-level DP (Table S1-3, Fig. f).**

{{table.s1_dp}}

- **Cost of privacy:** privacy costs utility steeply at this scale. The best private configuration
  ({{s1.dp.best_cfg}}) reaches {{s1.dp.best_f1}} at ε = {{s1.dp.best_eps}}. At the strongest guarantee in the grid,
  ε = {{s1.dp.low_eps}} ({{s1.dp.low_cfg}}), pooled macro-F1 falls to {{s1.dp.low_f1}}.
- **Why ε stays large:** with only 10 clients, any useful noise level leaves ε large. This is an expected property of
  client-level DP with very few clients, and motivates the record-level (per-tweet) DP design, which is planned.

**Operator view and ranking (Table S1-4).**
- **Triage recall:** {{s1.op.triage_r.fedavg_E1}} for FedAvg, against {{s1.op.triage_r.local_only}} for local-only
  and {{s1.op.triage_r.centralized}} for centralized.
- **Triage precision:** {{s1.op.triage_p.fedavg_E1}}, {{s1.op.triage_p.local_only}} and
  {{s1.op.triage_p.centralized}} respectively.
- **Ranking on held-out events:** the top of each event's ranking is almost entirely actionable. The base rates are
  {{s1.pk.base_actionable}} (actionable) and {{s1.pk.base_donation}} (donation).

{{table.s1_pk}}

{{table.s1_pk_class}}

- **Weak spot:** missing / trapped / found people. Their top-10 precision is far below what is achievable, and their
  recall under FedAvg is {{s1.op.missing_recall.fedavg_E1}}.

## Limitations

- **Text data:**
  - Ten events from 2013–2015, mostly English (one event in Spanish), with crowd labels.
  - Results describe this benchmark, not today's social-media streams.
  - The unseen-disaster test uses these same events (leave-one-out). A later test on 2016–2019 HumAID events, with a
    label mapping, is planned.
- **Model:**
  - Only a small head is federated; the encoder is frozen and shared.
  - Gains from federating the encoder, and its costs (communication, privacy), are not measured.
- **Privacy:**
  - Client-level DP with 10 clients gives large ε. The learning rate and the clip were tuned on non-private runs,
    outside the guarantee.
  - No record-level guarantee is given yet.
- **Statistics:**
  - 5 split seeds and 10 events limit the power of per-event comparisons. This is why per-event effects are
    classified against seed noise and not tested one by one.
- **Not yet shown:** that a better classifier changes a response decision. Phases B–C measure that end to end
  (decision regret).
