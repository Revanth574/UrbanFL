# Silo 2: federated building localisation and damage assessment from satellite imagery

*Draft section for the journal paper (target: IEEE Access). Every number below is filled in by
`experiments/paper_numbers.py` from the results JSON at the freeze tag (`docs/paper/numbers.json`).*

## Methods

**Task and data.**
- **Dataset:** xBD pre- and post-disaster image pairs (Maxar Open Data imagery, xView2 labels).
- **Clients:** {{s2.n_events}} disaster events, each one client: {{s2.events}}.
- **Splits:** each event's pairs are split into train / validation / test by spatial blocks, to limit leakage between
  neighbouring tiles. There are {{s2.seeds}} split seeds.
- **Stage 1:** building localisation from the pre-disaster image.
- **Stage 2:** per-pixel damage classification (no / minor / major damage, destroyed) from the pair.

**Models and training.**
- **Stage 1 model:** a U-Net with an ImageNet-initialised {{s2.loc.encoder}} encoder, {{s2.crop}}-pixel crops, batch
  {{s2.batch}}, mixed precision, AdamW, BCE + soft Dice loss.
- **Stage 2 model:** a Siamese network that shares the method's own stage-1 U-Net body between the pre and post
  images, with a new head on the concatenated features. It is trained with class-weighted cross-entropy on scored
  building pixels.
  - Every method starts stage 2 from its own stage-1 weights.
  - Scoring uses that method's own stage-1 masks, so no method borrows from another.
- **Learning rates:** chosen by a centralized validation-loss sweep on split seed 0: {{s2.loc.lr}} (stage 1) and
  {{s2.dmg.lr}} (stage 2).
- **Grid-edge check (stage 2), pre-registered:** an extra point at lr {{s2.edge.lr}} reached a best validation loss
  of {{s2.edge.loss}}. That does not beat the threshold {{s2.edge.threshold}}, so lr {{s2.edge.ref_lr}} was kept.

**Methods compared.**
- **Centralized:** pooled training data; {{s2.loc.epochs}} / {{s2.dmg.epochs}} epochs.
- **Local-only:** one model per event.
- **FedAvg:** E = 1, {{s2.loc.rounds}} / {{s2.dmg.rounds}} rounds. Aggregation averages BatchNorm statistics with
  the weights.
- **FedAvg + FT:** each client fine-tunes the FedAvg model for 0 to {{s2.dmg.ft_epochs}} epochs, chosen on its own
  validation loss.
- **Selection:** checkpoints are chosen on validation loss only; no selection reads test data.

**Metric.**
- **Stage 1:** pixel F1 of the localisation masks, pooled over all events' test sets.
- **Stage 2:** the official xView2 score, 0.3 × localisation F1 + 0.7 × the harmonic mean of the four damage-class
  F1s, with damage scored on building pixels and "no building" wherever stage 1 predicts none.
- **Uncertainty:** mean ± std over {{s2.seeds}} split seeds, and paired comparisons over seeds with a 95% CI.
- **Significance:** a difference is called significant only if its Holm-adjusted p across all
  {{stats.n_comparisons}} comparisons in the Silo 1 and Silo 2 sections is below 0.05. Tables give the raw p and that
  p; within-family values are in the supplement (`docs/paper/STATS_RULES.md`).
- **Follow-ups:** sensitivity and diagnostic runs were pre-registered before their results existed
  (`docs/STAGE2_PROTOCOL.md`) and run on split seed 0.

**Per-building probabilities.** For the planner (Silo 3), every method's stage-2 softmax is averaged over each
building's own pixels in an inference-only pass. The pass is checked to reproduce the committed per-building records
exactly.

## Results

**Stage 1: localisation (Table S2-1, Fig. g left).**

{{table.s2_loc}}

{{table.fam.s2_loc}}

- **Overall:** localisation is on par across the four methods; no paired difference is significant. For example,
  FedAvg − local-only is {{cmp.s2_loc.fedavg_minus_local_only.d}} (95% CI {{cmp.s2_loc.fedavg_minus_local_only.ci}};
  raw p {{cmp.s2_loc.fedavg_minus_local_only.p}}, Holm p {{cmp.s2_loc.fedavg_minus_local_only.ph}}).
- **Held-out event (descriptive).** On the one event outside the federation ({{s2.heldout.event}},
  {{s2.heldout.n_images}} images), the localisation F1 is:
  - FedAvg {{s2.heldout.fedavg}} and centralized {{s2.heldout.centralized}};
  - FedAvg + FT {{s2.heldout.fedavg_ft}};
  - local-only {{s2.heldout.local_only}}, the mean of the 9 client models.

  With a single event and {{s2.seeds}} seeds this describes one disaster, not generalisation to unseen disasters.
  Seed-to-seed intervals are given for scale only.

{{table.fam.s2_loc_heldout}}

**Stage 2: damage (Table S2-2, Fig. g right).**

{{table.s2_dmg}}

{{table.fam.s2_dmg}}

{{table.s2_dmg_class}}

- **FedAvg fails at damage assessment.** Its xView2 score ({{s2.dmg.fedavg}}) is far below local-only
  ({{s2.dmg.local_only}}).
  - FedAvg − local-only is {{cmp.s2_dmg.fedavg_minus_local_only.d}} (95% CI
    {{cmp.s2_dmg.fedavg_minus_local_only.ci}}; Holm p {{cmp.s2_dmg.fedavg_minus_local_only.ph}}; significant).
  - Almost all of the loss is in damage. The harmonic mean of the class F1s collapses to {{s2.dmg_hm.fedavg}},
    because the minor- and major-damage classes are almost never predicted.
- **Local fine-tuning recovers it.**
  - FedAvg + FT reaches {{s2.dmg.fedavg_ft}}, {{cmp.s2_dmg.fedavg_ft_minus_fedavg.d}} over FedAvg (95% CI
    {{cmp.s2_dmg.fedavg_ft_minus_fedavg.ci}}; Holm p {{cmp.s2_dmg.fedavg_ft_minus_fedavg.ph}}; significant).
  - It is on par with local-only ({{s2.dmg.local_only}}): the difference is
    {{cmp.s2_dmg.fedavg_ft_minus_local_only.d}} (95% CI {{cmp.s2_dmg.fedavg_ft_minus_local_only.ci}}; raw p
    {{cmp.s2_dmg.fedavg_ft_minus_local_only.p}}, Holm p {{cmp.s2_dmg.fedavg_ft_minus_local_only.ph}}; not
    significant).
- **Centralized:** centralized training ({{s2.dmg.centralized}}) has a lower mean than local-only, but not
  significantly: local-only − centralized is {{cmp.s2_dmg.local_only_minus_centralized.d}} (95% CI
  {{cmp.s2_dmg.local_only_minus_centralized.ci}}; raw p {{cmp.s2_dmg.local_only_minus_centralized.p}}, Holm p
  {{cmp.s2_dmg.local_only_minus_centralized.ph}}).

**Why: sensitivity and diagnostics (split seed 0, pre-registered).** On this seed the scores are FedAvg
{{s2.seed0.fedavg0}}, local-only {{s2.seed0.local0}} and centralized {{s2.seed0.central0}}.
- **More rounds help slightly:** FedAvg for 60 rounds scores {{s2.seed0.s1}} (S1).
- **A higher lr hurts:** lr 3e-4 scores {{s2.seed0.s2}} (S2).
- **D1, per-class logit offsets:** the FedAvg damage head is biased toward "no damage" and also less discriminative.
  Per-class logit offsets fitted on validation data raise the validation harmonic F1 from
  {{s2.d1.fedavg.val_hm_before}} to {{s2.d1.fedavg.val_hm_after}}. They raise the test score from
  {{s2.d1.fedavg.before}} to {{s2.d1.fedavg.after}}, about half the gap to centralized. For comparison, centralized
  goes from {{s2.d1.centralized.before}} to {{s2.d1.centralized.after}}.
- **A1, local-only with the pooled class weights (post-hoc):** it scores {{s2.seed0.a1}}. Local-only's lead therefore
  comes mainly from per-event specialisation, not from per-client class weighting.
- **Headline:** the headline protocol (30 rounds, lr 1e-4) is unchanged by these follow-ups.

## Limitations

- **Data size:** {{s2.n_events}} events and {{s2.seeds}} split seeds. Effects of about 0.01 in localisation F1 are
  within seed noise, and the class-wise damage F1s for rare classes are unstable.
- **Damage classes:** minor and major damage are rare and visually ambiguous. Every method's F1 on them is far below
  its F1 on no-damage and destroyed (Table S2-2, class rows), so these two classes dominate the harmonic-mean score.
- **Diagnostics:** the follow-ups (S1, S2, D1, A1) use one split seed. They explain the FedAvg failure but are not
  tested across seeds.
- **Algorithms:** only FedAvg and FedAvg + local fine-tuning are evaluated for imagery. Algorithms aimed at
  heterogeneous clients (FedProx, SCAFFOLD, personalised FL) are not yet compared.
- **Privacy:** no differential privacy is applied in Silo 2. Imagery clients share model updates, plus a one-off
  4-bin histogram of damage-class pixel counts for the class weights.
- **Licensing:** xBD imagery is used under its non-commercial licence. The public release will include no imagery.
- **Not yet shown:** whether these accuracy differences change response decisions. Silo 3 measures that directly
  (decision regret).
