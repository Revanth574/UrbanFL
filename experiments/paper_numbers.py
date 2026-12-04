"""
Paper numbers and section rendering (CLAUDE.md rule 1: every number in the paper comes from code).

Reads results JSON at a git ref (default: the freeze tag `freeze-silo12`), never the working tree, computes every
number the paper sections use, writes docs/paper/numbers.json (value + source file per key), and renders the section
sources docs/paper/src/*.md into docs/paper/*.md by replacing {{key}} placeholders. A placeholder without a value is an
error, so a number can only reach a section through this script.

    python -m experiments.paper_numbers [--ref freeze-silo12]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from src.fl.utils import holm

REPO = Path(__file__).resolve().parents[1]
SRC, OUT = REPO / "docs" / "paper" / "src", REPO / "docs" / "paper"
PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.\-]+)\s*\}\}")
LABEL = {"majority_global": "Majority (global)", "majority_local": "Majority (per client)", "local_only": "Local-only",
         "centralized": "Centralized", "local_only_adamw": "Local-only (AdamW)", "centralized_adamw": "Centralized (AdamW)",
         "fedavg_E1": "FedAvg, E = 1", "fedavg_E5_R200": "FedAvg, E = 5 (200 rounds)",
         "fedprox_mu0.001_E1": "FedProx, μ = 0.001", "fedprox_mu0.01_E1": "FedProx, μ = 0.01",
         "fedprox_mu0.1_E1": "FedProx, μ = 0.1 †", "ft1_fedavg_E1": "FedAvg + FT (≤ 1 epoch)",
         "ft2_fedavg_E1": "FedAvg + FT (≤ 2 epochs)", "fedavg": "FedAvg", "fedavg_ft": "FedAvg + FT"}


class Numbers:
    def __init__(self, ref: str):
        self.ref, self.values, self.sources, self._cache = ref, {}, {}, {}

    def load(self, path: str) -> dict:
        if path not in self._cache:
            r = subprocess.run(["git", "-C", str(REPO), "show", f"{self.ref}:{path}"], capture_output=True)
            if r.returncode != 0:
                raise FileNotFoundError(f"{path} not found at {self.ref}")
            self._cache[path] = json.loads(r.stdout)
        return self._cache[path]

    def put(self, key: str, value: str, source: str) -> None:
        if key in self.values:
            raise KeyError(f"duplicate key {key}")
        self.values[key], self.sources[key] = value, source


def f3(x: float) -> str:
    return f"{x:.3f}"


def ms(cell: dict, nd: int = 3) -> str:
    return f"{cell['mean']:.{nd}f} ± {cell['std']:.{nd}f}"


def pval(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def signed(x: float, nd: int = 3) -> str:
    return f"{x:+.{nd}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] +
                     ["| " + " | ".join(r) + " |" for r in rows])


# ── Silo 1 ─────────────────────────────────────────────────────────────────

def silo1(n: Numbers) -> None:
    src = "results/silo1_baselines/centralized_seed0/metrics.json"
    cfg = n.load(src)["config"]
    dd = cfg["dedup_stats"]
    n.put("s1.n_clients", str(dd["n_clients"]), src)
    n.put("s1.raw_rows", f"{dd['raw_rows']:,}", src)
    n.put("s1.final_rows", f"{dd['final_rows']:,}", src)
    n.put("s1.excluded_events", ", ".join(f"`{e}`" for e in dd["excluded_events"]), src)
    n.put("s1.dup_removed", f"{dd['dup_rows_removed_label_consistent'] + dd['dup_rows_removed_label_conflicting']:,}", src)
    n.put("s1.min_client_rows", str(dd["min_client_rows"]), src)
    n.put("s1.encoder", cfg["encoder"].split(" (")[0], src)
    n.put("s1.hidden", str(cfg["head"]["hidden"]), src)
    n.put("s1.epochs", str(cfg["epochs"]), src)
    n.put("s1.batch", str(cfg["batch_size"]), src)

    src = "results/silo1_fl/summary.json"
    fl = n.load(src)
    rows = fl["rows"]
    n.put("s1.seeds", str(len(fl["seeds"])), src)
    order = ["majority_global", "majority_local", "local_only", "local_only_adamw", "centralized", "centralized_adamw",
             "fedavg_E1", "fedavg_E5_R200", "fedprox_mu0.001_E1", "fedprox_mu0.01_E1", "fedprox_mu0.1_E1",
             "ft1_fedavg_E1", "ft2_fedavg_E1"]
    n.put("table.s1_main", table(["Method", "Pooled macro-F1", "Client-mean macro-F1 (D4)"],
                                 [[LABEL[m], ms(rows[m]["pooled_macro_f1"]), ms(rows[m]["d4_client_mean"])]
                                  for m in order]), src)
    for m in order:
        n.put(f"s1.f1.{m}", ms(rows[m]["pooled_macro_f1"]), src)
    pd = fl["paired_delta_fedavg_E1_vs"]
    for ref in ("local_only", "centralized", "local_only_adamw", "centralized_adamw"):
        n.put(f"s1.delta_fedavg.{ref}", signed(pd[ref]["mean"]), src)
        n.put(f"s1.p_fedavg.{ref}", pval(pd[ref]["p_paired_t"]), src)
    n.put("s1.headline_fedavg", LABEL[fl["headline"]["fedavg"]], src)
    n.put("s1.headline_selection", fl["headline_selection"], src)
    n.put("s1.ft_clients.ft1", f"{fl['ft_clients_fine_tuned']['ft1_fedavg_E1']['mean']:.1f}", src)
    n.put("s1.ft_clients.ft2", f"{fl['ft_clients_fine_tuned']['ft2_fedavg_E1']['mean']:.1f}", src)
    c = fl["communication"]["fedavg_E1"]
    n.put("s1.n_params", f"{c['n_params']:,}", src)
    n.put("s1.mb_per_round", f"{c['bytes_per_round'] / 1e6:.1f}", src)
    n.put("s1.mb_total_E1", f"{c['total_model_bytes'] / 1e6:.0f}", src)

    src = "results/silo1_unseen/summary.json"
    u = n.load(src)
    for m in ("local_only", "fedavg_E1", "centralized"):
        n.put(f"s1.unseen.{m}", ms(u["table"][m]["pooled_heldout_macro_f1"]), src)
    n.put("table.s1_unseen", table(["Method", "Pooled held-out macro-F1", "Event-mean D4 macro-F1"],
                                   [[LABEL[m], ms(u["table"][m]["pooled_heldout_macro_f1"]),
                                     ms(u["table"][m]["event_mean_d4_macro_f1"])]
                                    for m in ("local_only", "centralized", "fedavg_E1")]), src)
    ps = u["paired_tests"]["over_seeds_pooled_macro_f1"]
    for k in ("fedavg_E1_minus_local_only", "fedavg_E1_minus_centralized", "centralized_minus_local_only"):
        n.put(f"s1.unseen.d.{k}", signed(ps[k]["mean"]), src)
        n.put(f"s1.unseen.p.{k}", pval(ps[k]["p_paired_t_holm"]), src)
    pe = u["paired_tests"]["over_events_seed_mean_d4_macro_f1"]["fedavg_E1_minus_centralized"]
    n.put("s1.unseen.events_wl", f"{pe['wins']}/{pe['losses']}", src)
    v = u["fedavg_vs_centralized_over_events"]
    n.put("s1.unseen.verdict", v["verdict"], src)
    n.put("s1.unseen.clear_fedavg", str(v["clear"]["fedavg_better"]), src)
    n.put("s1.unseen.clear_central", str(v["clear"]["centralized_better"]), src)
    src = "results/silo1_unseen/summary_per_fold_lr.json"
    upf = n.load(src)
    n.put("s1.unseen_pf.d.fedavg_E1_minus_centralized",
          signed(upf["paired_tests"]["over_seeds_pooled_macro_f1"]["fedavg_E1_minus_centralized"]["mean"]), src)
    n.put("s1.unseen_pf.p.fedavg_E1_minus_centralized",
          pval(upf["paired_tests"]["over_seeds_pooled_macro_f1"]["fedavg_E1_minus_centralized"]["p_paired_t_holm"]), src)
    n.put("s1.unseen_pf.verdict", upf["fedavg_vs_centralized_over_events"]["verdict"], src)

    src = "results/silo1_dp/summary.json"
    dp = n.load(src)
    n.put("s1.dp.delta", f"{dp['delta']:g}", src)
    n.put("s1.dp.rounds", str(dp["rounds"]), src)
    dp_rows = sorted(dp["rows"].items(), key=lambda kv: (kv[1]["epsilon"] is not None, -(kv[1]["epsilon"] or 0)))
    n.put("table.s1_dp", table(
        ["z", "C", "q", "ε (δ = 1e-5)", "Pooled macro-F1 (final round)", "Δ vs FedAvg E = 1"],
        [[f"{r['noise_multiplier']:g}", f"{r['clip']:g}", f"{r['client_fraction']:g}",
          "∞ (no noise)" if r["epsilon"] is None else f"{r['epsilon']:.1f}", ms(r["pooled_macro_f1"]),
          signed(r["delta_vs_fedavg_E1"]["mean"])] for _, r in dp_rows]), src)
    finite = [r for r in dp["rows"].values() if r["epsilon"] is not None]
    best = max(finite, key=lambda r: r["pooled_macro_f1"]["mean"])
    eps_min = min(r["epsilon"] for r in finite)       # the strongest privacy setting; its best configuration
    low = max((r for r in finite if r["epsilon"] == eps_min), key=lambda r: r["pooled_macro_f1"]["mean"])
    n.put("s1.dp.low_cfg", f"z = {low['noise_multiplier']:g}, C = {low['clip']:g}, q = {low['client_fraction']:g}", src)
    n.put("s1.dp.best_f1", ms(best["pooled_macro_f1"]), src)
    n.put("s1.dp.best_eps", f"{best['epsilon']:.1f}", src)
    n.put("s1.dp.best_cfg", f"z = {best['noise_multiplier']:g}, C = {best['clip']:g}, q = {best['client_fraction']:g}", src)
    n.put("s1.dp.low_eps", f"{low['epsilon']:.1f}", src)
    n.put("s1.dp.low_f1", ms(low["pooled_macro_f1"]), src)
    n.put("s1.dp.n_configs", str(len(dp["rows"])), src)

    src = "results/silo1_operator/summary.json"
    op = n.load(src)
    for m in ("local_only", "fedavg_E1", "centralized"):
        d = op["methods"][m]
        n.put(f"s1.op.triage_r.{m}", ms(d["triage_recall"]), src)
        n.put(f"s1.op.triage_p.{m}", ms(d["triage_precision"]), src)
    n.put("s1.op.missing_recall.fedavg_E1", ms(op["methods"]["fedavg_E1"]["per_class"]["missing"]["recall"]), src)
    n.put("s1.op.actionable", ", ".join(op["actionable_classes"]), src)

    src = "results/silo1_precision_at_k/metrics.json"
    pk = n.load(src)["metrics"]
    sh = pk["primary_unseen_disaster"]["shared_lr"]
    rows_pk = []
    for m in ("local_only", "centralized", "fedavg_E1"):
        d = sh[m]
        rows_pk.append([LABEL[m], ms(d["actionable/k10"]["precision"]), f"{d['actionable/k10']['lift']['mean']:.2f}",
                        ms(d["actionable/k50"]["precision"]), ms(d["donation/k10"]["precision"]),
                        f"{d['donation/k10']['lift']['mean']:.2f}"])
    n.put("table.s1_pk", table(["Method", "Actionable P@10", "lift", "Actionable P@50", "Donation P@10", "lift"],
                               rows_pk), src)
    n.put("s1.pk.base_actionable", f3(sh["fedavg_E1"]["actionable/k10"]["base_rate"]["mean"]), src)
    n.put("s1.pk.base_donation", f3(sh["fedavg_E1"]["donation/k10"]["base_rate"]["mean"]), src)
    pc = sh["fedavg_E1"]
    n.put("table.s1_pk_class", table(["Class (FedAvg, held-out events)", "P@10", "best achievable"],
                                     [[c, ms(pc[f"per_class/{c}/k10"]["precision"]),
                                       f3(pc[f"per_class/{c}/k10"]["best_achievable"]["mean"])]
                                      for c in ("injured_dead", "infra_damage", "displaced", "missing", "donation")]), src)

    src = "results/silo1_rerun_check/conclusions.json"
    cc = n.load(src)
    exact = sum(c["totals"]["exact"] for c in cc["checks"] if c["totals"]["mismatch"] == 0)
    n.put("s1.rerun.exact", str(exact), src)
    n.put("s1.rerun.archived", str(sum(c["totals"]["mismatch"] for c in cc["checks"] if c["totals"]["exact"] == 0)), src)
    n.put("s1.rerun.changes", str(sum(len(cc[k]["conclusion_changes"]) for k in ("unseen_shared", "unseen_per_fold", "dp"))),
          src)


# ── Silo 2 ─────────────────────────────────────────────────────────────────

def _holm_table(paired: dict, keys: list[str]) -> tuple[str, dict]:
    adj = holm({k: paired[k]["p_paired_t"] for k in keys})
    rows = [[k.replace("_minus_", " − ").replace("fedavg_ft", "FedAvg+FT").replace("fedavg", "FedAvg")
             .replace("local_only", "local-only").replace("centralized", "centralized"),
             signed(paired[k]["mean"]), pval(paired[k]["p_paired_t"]), pval(adj[k])] for k in keys]
    return table(["Paired difference (3 seeds)", "mean", "p (paired t)", "p (Holm)"], rows), adj


def silo2(n: Numbers) -> None:
    for stage in ("loc", "dmg"):
        src = f"results/silo2_{stage}/fedavg_seed0/metrics.json"
        c = n.load(src)["config"]
        n.put(f"s2.{stage}.lr", f"{c['lr']:g}", src)
        n.put(f"s2.{stage}.rounds", str(c["rounds"]), src)
        n.put(f"s2.{stage}.encoder", str(c["encoder"]), src)
        src = f"results/silo2_{stage}/fedavg_ft_seed0/metrics.json"
        n.put(f"s2.{stage}.ft_epochs", str(n.load(src)["config"]["ft_epochs"]), src)
        src = f"results/silo2_{stage}/centralized_seed0/metrics.json"
        n.put(f"s2.{stage}.epochs", str(n.load(src)["config"]["epochs"]), src)
    c = n.load("results/silo2_loc/fedavg_seed0/metrics.json")["config"]
    n.put("s2.crop", str(c["crop"]), "results/silo2_loc/fedavg_seed0/metrics.json")
    n.put("s2.batch", str(c["batch_size"]), "results/silo2_loc/fedavg_seed0/metrics.json")

    src = "results/silo2_loc/summary.json"
    loc = n.load(src)
    n.put("s2.seeds", str(len(loc["seeds"])), src)
    n.put("s2.n_events", str(len(loc["methods"]["fedavg"]["test_loc_f1_per_event"])), src)
    n.put("s2.events", ", ".join(f"`{e}`" for e in sorted(loc["methods"]["fedavg"]["test_loc_f1_per_event"])), src)
    meths = ("centralized", "local_only", "fedavg", "fedavg_ft")
    n.put("table.s2_loc", table(["Method", "Pooled test localisation F1", "excl. socal-fire (sensitivity)"],
                                [[LABEL[m], ms(loc["methods"][m]["test_pooled_loc_f1 (headline)"]),
                                  ms(loc["methods"][m]["test_pooled_loc_f1_excl_socal_fire (sensitivity)"])]
                                 for m in meths]), src)
    for m in meths:
        n.put(f"s2.loc.{m}", ms(loc["methods"][m]["test_pooled_loc_f1 (headline)"]), src)
    keys = ["fedavg_minus_local_only", "fedavg_minus_centralized", "centralized_minus_local_only",
            "fedavg_ft_minus_fedavg", "fedavg_ft_minus_local_only", "fedavg_ft_minus_centralized"]
    t, adj = _holm_table(loc["paired"], keys)
    n.put("table.s2_loc_paired", t, src)
    for k in keys:
        n.put(f"s2.loc.d.{k}", signed(loc["paired"][k]["mean"]), src)
        n.put(f"s2.loc.ph.{k}", pval(adj[k]), src)

    src = "results/silo2_dmg/summary.json"
    dm = n.load(src)
    n.put("table.s2_dmg", table(["Method", "xView2 score", "Localisation F1", "Damage F1 (harmonic mean)"],
                                [[LABEL[m], ms(dm["methods"][m]["test_xview2_score (headline)"]),
                                  ms(dm["methods"][m]["test_loc_f1"]), ms(dm["methods"][m]["test_damage_f1_harmonic"])]
                                 for m in meths]), src)
    for m in meths:
        n.put(f"s2.dmg.{m}", ms(dm["methods"][m]["test_xview2_score (headline)"]), src)
        n.put(f"s2.dmg_hm.{m}", ms(dm["methods"][m]["test_damage_f1_harmonic"]), src)
    pcl = dm["methods"]
    n.put("table.s2_dmg_class", table(["Damage class F1"] + [LABEL[m] for m in meths],
                                      [[c] + [ms(pcl[m]["test_damage_f1_per_class"][c]) for m in meths]
                                       for c in ("no-damage", "minor-damage", "major-damage", "destroyed")]), src)
    keys = ["fedavg_minus_local_only", "fedavg_minus_centralized", "local_only_minus_centralized",
            "fedavg_ft_minus_fedavg", "fedavg_ft_minus_local_only", "fedavg_ft_minus_centralized"]
    t, adj = _holm_table(dm["paired"], keys)
    n.put("table.s2_dmg_paired", t, src)
    for k in keys:
        n.put(f"s2.dmg.d.{k}", signed(dm["paired"][k]["mean"]), src)
        n.put(f"s2.dmg.ph.{k}", pval(adj[k]), src)

    src = "results/silo2_dmg/lr_sweep/edge_check.json"
    e = n.load(src)
    n.put("s2.edge.lr", f"{e['edge_lr']:g}", src)
    n.put("s2.edge.loss", f"{e['edge_best_val_loss']:.4f}", src)
    n.put("s2.edge.threshold", f"{e['threshold']:.4f}", src)
    n.put("s2.edge.ref_lr", f"{e['reference_lr']:g}", src)
    for tag, path in (("s1", "results/silo2_dmg/sensitivity/S1_fedavg_R60_lr0.0001_seed0/metrics.json"),
                      ("s2", "results/silo2_dmg/sensitivity/S2_fedavg_R30_lr0.0003_seed0/metrics.json"),
                      ("a1", "results/silo2_dmg/ablation/A1_local_only_pooled_weights_seed0/metrics.json"),
                      ("fedavg0", "results/silo2_dmg/fedavg_seed0/metrics.json"),
                      ("local0", "results/silo2_dmg/local_only_seed0/metrics.json"),
                      ("central0", "results/silo2_dmg/centralized_seed0/metrics.json")):
        n.put(f"s2.seed0.{tag}", f3(n.load(path)["metrics"]["test_xview2_score"]), path)
    src = "results/silo2_dmg/diagnostics/D1_seed0/metrics.json"
    d1 = n.load(src)["metrics"]["methods"]
    for m in ("fedavg", "centralized"):
        n.put(f"s2.d1.{m}.before", f3(d1[m]["without_offsets"]["xview2_score"]), src)
        n.put(f"s2.d1.{m}.after", f3(d1[m]["with_offsets"]["xview2_score"]), src)
        n.put(f"s2.d1.{m}.val_hm_before", f3(d1[m]["offset_fit"]["val_harmonic_before"]), src)
        n.put(f"s2.d1.{m}.val_hm_after", f3(d1[m]["offset_fit"]["val_harmonic_after"]), src)


def render(values: dict, src_dir: Path = SRC, out_dir: Path = OUT) -> list[Path]:
    written = []
    for p in sorted(src_dir.glob("*.md")):
        text = p.read_text(encoding="utf-8")
        missing = sorted({k for k in PLACEHOLDER.findall(text) if k not in values})
        if missing:
            raise KeyError(f"{p.name}: no value for {missing}")
        body = PLACEHOLDER.sub(lambda m: values[m.group(1)], text)
        rel = p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else p.name
        head = (f"<!-- GENERATED by experiments/paper_numbers.py from {rel}; "
                f"edit the source, not this file. Numbers: docs/paper/numbers.json -->\n\n")
        out = out_dir / p.name
        out.write_text(head + body, encoding="utf-8")
        written.append(out)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="freeze-silo12")
    a = ap.parse_args(argv)
    n = Numbers(a.ref)
    silo1(n)
    silo2(n)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", f"{a.ref}^{{commit}}"], capture_output=True,
                            text=True, check=True).stdout.strip()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "numbers.json").write_text(json.dumps(
        {"ref": a.ref, "ref_commit": commit,
         "values": {k: {"value": v, "source": n.sources[k]} for k, v in sorted(n.values.items())}},
        indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    files = render(n.values)
    print(f"{len(n.values)} numbers from {a.ref} ({commit[:7]}); rendered {[f.name for f in files]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
