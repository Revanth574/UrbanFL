"""Paper rendering: every placeholder must have a value; numbers come from the freeze tag."""

import pytest

from experiments import paper_numbers as P


def test_render_fills_placeholders_and_refuses_unknown_keys(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    (src / "a.md").write_text("F1 = {{x.f1}} and {{ x.p }}.", encoding="utf-8")
    files = P.render({"x.f1": "0.649 ± 0.009", "x.p": "< 0.001"}, src, out)
    text = files[0].read_text(encoding="utf-8")
    assert "F1 = 0.649 ± 0.009 and < 0.001." in text and text.startswith("<!-- GENERATED")
    (src / "b.md").write_text("{{missing.key}}", encoding="utf-8")
    with pytest.raises(KeyError, match="missing.key"):
        P.render({"x.f1": "1", "x.p": "2"}, src, out)


def test_numbers_come_from_the_tag_and_sources_have_values():
    n = P.Numbers("freeze-silo12")
    P.silo1(n)
    P.silo2(n)
    assert all(n.sources[k].startswith("results/") for k in n.values)
    P.statistics(n)
    assert all(n.sources[k].startswith(("results/", "experiments/paper_numbers.py")) for k in n.values)
    for p in P.SRC.glob("*.md"):                                    # every committed source renders
        keys = set(P.PLACEHOLDER.findall(p.read_text(encoding="utf-8")))
        assert keys <= set(n.values), (p.name, sorted(keys - set(n.values)))


def test_comparisons_holm_and_the_heldout_row_recomputed_from_runs():
    rows = P.comparisons(P.Numbers("freeze-silo12"))
    for fam in {r["family"] for r in rows}:
        fr = sorted((r for r in rows if r["family"] == fam), key=lambda r: r["p_raw"])
        assert all(r["p_raw"] <= r["p_holm_family"] <= r["p_holm_all"] <= 1 for r in fr)
        assert [r["p_holm_family"] for r in fr] == sorted(r["p_holm_family"] for r in fr)     # step-down monotone
    held = {r["comparison"]: r for r in rows if r["family_id"] == P.HELDOUT_FAMILY}
    assert len(held) == 6 and "18 images" in held["fedavg_minus_local_only"]["note"]
    assert held["fedavg_minus_local_only"]["mean"] == pytest.approx(0.7410181873457825 - 0.4546397961853401)
    assert all(r["verdict"] == "descriptive" for r in held.values())
    for r in rows:                                                    # CI brackets the mean
        assert r["ci95"][0] <= r["mean"] <= r["ci95"][1]
    # the stored Silo 1 Holm values agree with the recomputation
    s1 = {r["comparison"]: r for r in rows if r["family"] == "S1 unseen events (shared lr): pooled macro-F1 over seeds"}
    assert s1["fedavg_E1_minus_local_only"]["p_holm_family"] == pytest.approx(5.100097011120042e-06)


def test_verdict_wording_follows_stats_rules():
    base = {"family_id": "x", "p_holm_family": 0.01}
    assert P.verdict({**base, "p_holm_all": 0.04}) == "significant"
    assert P.verdict({**base, "p_holm_all": 0.06}).startswith("significant within its family, not after")
    assert P.verdict({**base, "p_holm_family": 0.2, "p_holm_all": 0.6}) == "not significant"
    assert P.verdict({"family_id": P.HELDOUT_FAMILY, "p_holm_family": 0.001, "p_holm_all": 0.001}) == "descriptive"
    lo, hi = P._ci95(0.0, 1.0, 3)                                     # t(0.975, 2) = 4.303
    assert hi == pytest.approx(4.302653 / 3 ** 0.5, rel=1e-5) and lo == -hi


def test_no_p_value_wording_for_descriptive_claims_in_the_drafts():
    for p in P.SRC.glob("silo*.md"):
        text = p.read_text(encoding="utf-8")
        assert f"cmp.{P.HELDOUT_FAMILY}" not in text or ".p}}" not in text.split(f"cmp.{P.HELDOUT_FAMILY}")[1][:12]
        assert "within each\n  family" not in text                    # old within-family-only rule is gone


def test_formatting():
    assert P.ms({"mean": 0.64865, "std": 0.008767}) == "0.649 ± 0.009"
    assert P.pval(0.0004) == "< 0.001" and P.pval(0.0456) == "0.046" and P.signed(-0.0016) == "-0.002"
