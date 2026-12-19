"""3 assert-based CPU tests, no framework. Run: python -m tests.smoke_tests"""
from __future__ import annotations

import contextlib
import io
import json
import pathlib
import tempfile
from types import SimpleNamespace

from src.pipeline import PIPELINES, answer_query, QueryResult


def _false(name):
    raise AssertionError(name)


def test_pipeline_ablation_changes_contexts():
    """crag must actually route through the evaluator (so contexts differ when the evaluator says
    Incorrect), while baseline must pass the retrieved contexts straight to generation. The
    generator's contract is checked here too: why an answer ended must survive the stream parser
    and the chain."""
    captured = {}

    class Hy:
        def retrieve(self, q):
            return [{"text": "the passage", "doc_id": 1}]

        def rerank(self, q, docs, k):
            return docs[:k]

    class Crag:
        calls = 0

        def evaluate(self, q, docs):
            self.calls += 1
            return {"action": "Incorrect", "strips": []}

    def generate(prompt):
        captured["prompt"] = prompt
        return ("ans", 10, 5, 12.0, "stop")

    crag = Crag()
    row = {"question": "q", "question_id": "q0", "answer": "a"}

    crag.calls, captured["prompt"] = 0, None
    answer_query(PIPELINES["crag"], Hy(), crag, generate, row)
    crag_prompt = captured["prompt"]
    assert crag.calls == 1, "crag pipeline must call the evaluator"
    assert "the passage" not in crag_prompt, "Incorrect must strip context"

    out = answer_query(PIPELINES["baseline"], Hy(), crag, generate, row)
    assert crag.calls == 1, "baseline must NOT call the evaluator"
    assert "the passage" in captured["prompt"], "baseline passes contexts through"
    assert out.extra["finish_reason"] == "stop", out.extra

    # serve_generate against a fake stream shaped like vLLM's: text chunks, a last chunk that
    # carries finish_reason, then a usage-only chunk with no choices. This is the only place its
    # stream parsing can run without a GPU.
    from src.runner.serve import serve_generate

    def ev(content=None, finish=None, usage=None):
        has_choice = content is not None or finish is not None
        return SimpleNamespace(
            usage=usage,
            choices=[SimpleNamespace(finish_reason=finish,
                                     delta=SimpleNamespace(content=content))] if has_choice else [])

    def client(*events):
        class Client:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        return iter(list(events))
        return Client()

    usage = ev(usage=SimpleNamespace(prompt_tokens=7, completion_tokens=2))
    text, p_tok, c_tok, ttft, finish = serve_generate(
        client(ev("Hel"), ev("lo"), ev(finish="length"), usage), "m", "p", 8)
    assert (text, p_tok, c_tok, finish) == ("Hello", 7, 2, "length")
    assert ttft is not None and ttft >= 0
    # A stream without finish_reason gives None, never "stop": a missing field must not read as
    # "nothing was cut". A missing usage block raises instead of returning zero tokens.
    assert serve_generate(client(ev("Hi"), usage), "m", "p", 8)[4] is None
    try:
        serve_generate(client(ev("Hi")), "m", "p", 8)
        _false("a missing usage block must raise, not return zero tokens")
    except RuntimeError:
        pass


def test_index_cache_round_trips():
    """Second load of a cached corpus must return the same retrieval ranking — the cache key must
    track corpus content, so a mutated corpus can never hit a stale index."""
    from src.retrieval.retriever import Retriever

    corpus = [f"passage {i} about topic {i % 3}" for i in range(6)]
    with tempfile.TemporaryDirectory() as tmp:
        a = Retriever(corpus, device="cpu", cache_dir=tmp)
        a_ids = [d["doc_id"] for d in a.retrieve("topic 0", k=3)]
        b = Retriever(corpus, device="cpu", cache_dir=tmp)
        assert a_ids == [d["doc_id"] for d in b.retrieve("topic 0", k=3)], "cache must round-trip"
        c = Retriever(corpus + ["a new passage"], device="cpu", cache_dir=tmp)
        assert c.root != a.root, "corpus change must re-key the cache dir"


def test_analysis_math():
    """Cross-cell statistics, on the fixture tree and on known answers. The fixture is
    hand-computed: baseline adj_acc 62, faithfulness 0.75, crag 0.80, so Pareto_vs_latency must
    keep both, Pareto_vs_cost drops baseline (same cost, worse score)."""
    from analysis.scorecard import (_scipy_p, bh_fdr, cell_pairs, cell_row, load_cells,
                                    mcnemar_p, pareto)
    from src.monitor.labels import _kappa

    cells = load_cells(pathlib.Path("tests/fixture/results"))
    rows = [cell_row(c) for c in cells.values()]
    assert len(rows) == 2, rows

    f_lat = {r["cell"] for r in pareto(rows, "lat_p95_ms", "faithfulness", True, True)}
    assert f_lat == {"baseline-qwen2.5-1.5b", "crag-qwen2.5-1.5b"}, f_lat

    f_cost = {r["cell"] for r in pareto(rows, "api_usd", "faithfulness", True, True)}
    assert f_cost == {"crag-qwen2.5-1.5b"}, f_cost

    by_cell = {r["cell"]: r for r in rows}
    assert by_cell["baseline-qwen2.5-1.5b"]["faithfulness"] == 0.75
    assert by_cell["crag-qwen2.5-1.5b"]["lat_p95_ms"] == 1200.0

    # A cell with a red gate, or one on a capped corpus, must never reach a roll-up, and each
    # one left out is announced.
    good = cells["crag-qwen2.5-1.5b"]
    said = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(said):
        d = pathlib.Path(tmp) / "cell"
        d.mkdir()
        for bad in ({"gates": {"g": False}}, {"corpus": {"max_paras": 1000}}):
            d.joinpath("scorecard.json").write_text(json.dumps({**good, **bad}), encoding="utf-8")
            assert load_cells(pathlib.Path(tmp)) == {}, bad
        d.joinpath("scorecard.json").write_text(json.dumps(good), encoding="utf-8")
        assert list(load_cells(pathlib.Path(tmp))) == [good["cell"]]
    assert said.getvalue().count("SKIP") == 2, said.getvalue()

    # Known answers. Each was checked against scipy.stats before it was written here.
    assert bh_fdr([]) == []
    assert all(abs(a - b) < 1e-12 for a, b in zip(bh_fdr([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04]))
    assert all(abs(a - b) < 1e-12 for a, b in zip(bh_fdr([0.01, 0.02, 0.9]), [0.03, 0.03, 0.9]))
    assert mcnemar_p(3, 0) == 0.25 and mcnemar_p(5, 1) == 0.21875
    assert mcnemar_p(0, 0) == 1.0 and mcnemar_p(5, 5) == 1.0
    assert cell_pairs({"crag-m1": {}, "baseline-m1": {}, "baseline-m2": {}}) == [
        ("crag-m1", "baseline-m1")]
    # Wilcoxon needs ten non-zero differences; ten of one sign give 2 / 2**10.
    assert _scipy_p([(2.0, 1.0)] * 9) is None
    assert _scipy_p([(2.0, 1.0)] * 10) == 2 / 1024
    assert _scipy_p([(2.0, 1.0)] * 10 + [(1.0, 2.0)] * 10) == 1.0
    assert _kappa(["A", "A", "B", "B"], ["A", "A", "B", "B"]) == 1.0
    assert _kappa(["A", "A", "B", "B"], ["B", "B", "A", "A"]) == -1.0
    assert _kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]) == 0.0


TESTS = [test_pipeline_ablation_changes_contexts,
         test_index_cache_round_trips,
         test_analysis_math]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print(f"ok: {t.__name__}")
    print(f"{len(TESTS)}/{len(TESTS)} passed")
