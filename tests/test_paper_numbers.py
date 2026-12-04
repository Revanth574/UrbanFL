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
    for p in P.SRC.glob("*.md"):                                    # every committed source renders
        keys = set(P.PLACEHOLDER.findall(p.read_text(encoding="utf-8")))
        assert keys <= set(n.values), (p.name, sorted(keys - set(n.values)))


def test_formatting():
    assert P.ms({"mean": 0.64865, "std": 0.008767}) == "0.649 ± 0.009"
    assert P.pval(0.0004) == "< 0.001" and P.pval(0.0456) == "0.046" and P.signed(-0.0016) == "-0.002"
