"""Verbalising a loaded case with the engine: load, levels, audience, conversation,
provenance. Real Chroma + BM25 with fake embeddings; the generator is injected, so no
Ollama, no ROS and no model download are needed. Skipped without the LangChain stack.
"""
import json
import os
import sys
import types

import pytest

pytest.importorskip("langchain_chroma")
pytest.importorskip("langchain_community")
pytest.importorskip("rank_bm25")
pytest.importorskip("networkx")

# Heavy / optional modules the engine imports but these tests never use.
for name, attr in (("pyvis", None), ("pyvis.network", "Network"),
                   ("langchain_huggingface", "HuggingFaceEmbeddings"),
                   ("langchain_ollama", "ChatOllama")):
    try:
        __import__(name)
    except ImportError:  # pragma: no cover
        mod = types.ModuleType(name)
        if attr:
            setattr(mod, attr, object)
        sys.modules[name] = mod

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "graph_rag_ros"))
sys.path.insert(0, os.path.dirname(__file__))
import graph_rag_ros as g  # noqa: E402,I100
from test_explanation import STATES, hyps  # noqa: E402,I100

SOURCES = [
    {"name": "recording", "role": "evidence", "graph": "none", "title": "THE RECORDING"},
    {"name": "hypotheses", "role": "hypothesis", "title": "HYPOTHESES"},
]
REC = ("# how to read\n"
       "t=  0.00 s  START  node robot (robot)\n"
       "t=  0.50 s  STATE  robot: speed=0.5\n"
       "t=  4.10 s  STATE  robot: speed=0.4 zebra\n"
       "t= 11.20 s  EDGE DELETED  robot -RT-> bottle\n")


def make_case(folder, extra=None, decision="abstained"):
    folder.mkdir()
    for n in (1, 2, 3):
        items = hyps(n) + ([extra(n)] if extra else [])
        (folder / f"hypotheses_detail_{n}.json").write_text(json.dumps(items))
    (folder / "conclusion.json").write_text(json.dumps(
        {"id": "conclusion", "decision": decision, "text": "SECRET-CONCLUSION"}))
    (folder / "evidence").mkdir()
    (folder / "evidence" / "recording.txt").write_text(REC)
    return str(folder)


@pytest.fixture
def rag(tmp_path):
    return g.RAGServer(chroma_path=str(tmp_path / "chroma"),
                       embeddings=DeterministicFakeEmbedding(size=32), sources=SOURCES,
                       hypothesis_states=STATES, ontology="none",
                       system_description="a robot that carries a bottle")


@pytest.fixture
def loaded(rag, tmp_path):
    rag.load_case(make_case(tmp_path / "case_a"))
    return rag


class Echo:
    """A fake generator that records the prompts it receives."""

    def __init__(self):
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        return f"answer {len(self.prompts)}"


def test_state_vocabulary_keeps_the_level():
    states = g.normalize_hypothesis_states({"s": {"trust": "open", "level": 3}})
    assert states["s"]["level"] == 3
    with pytest.raises(ValueError):
        g.normalize_hypothesis_states({"s": {"trust": "open", "level": 7}})


def test_load_case_indexes_hypotheses_and_recording_but_not_the_conclusion(loaded):
    assert set(loaded.hypotheses) == {"H01", "H02", "H03", "H04"}
    assert loaded.case.decision == "abstained"
    rec = json.loads(loaded.retrieve_documents("zebra", k=8, collection="recording"))
    assert any("zebra" in r["content"] for r in rec["results"])
    everything = json.dumps(
        [loaded.retrieve_documents("conclusion SECRET", k=20, collection=c)
         for c in ("recording", "hypotheses")])
    assert "SECRET-CONCLUSION" not in everything


def test_the_recording_does_not_pollute_the_graph(rag, tmp_path):
    before = rag.graph_rag.number_of_nodes()
    rag.load_case(make_case(tmp_path / "case_a"))
    # only the 4 Hypothesis nodes were added; no Node/Function/Log from the recording
    assert rag.graph_rag.number_of_nodes() == before + 4


def test_loading_another_case_replaces_the_first(loaded, tmp_path):
    def extra(n):
        return {"id": "H09", "text": "Slippery floor", "state": "discarded_by_evidence",
                "check": "x"} if n == 3 else {"id": "H09", "text": "Slippery floor",
                                               "state": "discarded_by_evidence"}
    loaded.load_case(make_case(tmp_path / "case_b", extra=extra, decision="accepted"))
    assert "H09" in loaded.hypotheses and loaded.case.decision == "accepted"
    loaded.load_case(make_case(tmp_path / "case_c"))
    assert "H09" not in loaded.hypotheses and not loaded.graph_rag.has_node("Hypothesis::H09")
    hyp_ids = {r["hypothesis_id"] for r in json.loads(
        loaded.retrieve_documents("Slippery", k=20, collection="hypotheses"))["results"]}
    assert "H09" not in hyp_ids
    assert {c for c in loaded.indexes["recording"].documents if c.metadata.get("case_id") == "case_a"} == set()


def test_explain_needs_a_case(rag):
    with pytest.raises(ValueError, match="no case loaded"):
        rag.explain("why?", generate=Echo())


def test_levels_decide_what_the_generator_reads(loaded):
    gen = Echo()
    rec = loaded.explain("Why did you lose the bottle?", levels="N1,N4", generate=gen)
    assert rec.hypothesis_ids == ["H02", "H03"]           # N4 (most probable) + N1 (an ablation)
    assert "H01" not in rec.context and "H04" not in rec.context
    assert rec.levels == [1, 4]
    full = loaded.explain("Why?", generate=gen)
    assert set(full.hypothesis_ids) == {"H01", "H02", "H03", "H04"}


def test_all_hypotheses_reach_the_prompt_whatever_k(loaded):
    rec = loaded.explain("completely unrelated words", k=1, generate=Echo())
    assert len(rec.hypothesis_ids) == 4


def test_the_conclusion_never_reaches_the_prompt_but_is_recorded_for_scoring(loaded):
    rec = loaded.explain("Why?", generate=Echo())
    assert "SECRET-CONCLUSION" not in rec.prompt and "abstained" not in rec.prompt
    assert rec.case_decision == "abstained"


def test_recording_only_steps_leave_the_hypotheses_out(loaded):
    rec = loaded.explain("Why?", collections=["recording"], generate=Echo())
    assert rec.hypothesis_ids == [] and "HYPOTHESES" not in rec.context
    assert "THE RECORDING" in rec.context and "A discarded hypothesis" not in rec.prompt


def test_evidence_all_gives_the_whole_recording_in_order(loaded):
    rec = loaded.explain("zzz", evidence="all", collections=["recording"], generate=Echo())
    ctx = rec.context
    assert ctx.index("t = 0-2 s") < ctx.index("t = 4-6 s") < ctx.index("t = 10-12 s")
    assert "DELETED" in ctx and "zebra" in ctx


def test_audience_changes_the_wording_not_the_content(loaded):
    gen = Echo()
    user = loaded.explain("Why?", audience="user", generate=gen)
    expert = loaded.explain("Why?", audience="expert", generate=gen)
    assert user.hypothesis_ids == expert.hypothesis_ids
    assert "no technical background" in user.prompt and "robotics engineer" in expert.prompt
    assert "p=" not in user.context and "p=1" in expert.context
    with pytest.raises(ValueError, match="unknown audience"):
        loaded.explain("Why?", audience="child", generate=gen)


def test_follow_up_conversation(loaded):
    gen = Echo()
    first = loaded.explain("Why did you lose it?", interaction="follow_up", session="s1",
                           generate=gen)
    second = loaded.explain("And the camera?", interaction="follow_up", session="s1",
                            generate=gen)
    other = loaded.explain("Hi", interaction="follow_up", session="s2", generate=gen)
    assert (first.turn, second.turn, other.turn) == (1, 2, 1)
    assert "CONVERSATION SO FAR" not in first.prompt
    assert "Person: Why did you lose it?\nYou: answer 1" in second.prompt
    assert "FOLLOW-UP QUESTION (turn 2)" in second.prompt
    with pytest.raises(ValueError, match="session"):
        loaded.explain("x", interaction="follow_up", generate=gen)


def test_single_turn_does_not_keep_history(loaded):
    gen = Echo()
    loaded.explain("one", session="s", generate=gen)
    two = loaded.explain("two", session="s", generate=gen)
    assert "CONVERSATION SO FAR" not in two.prompt and loaded.sessions == {}


def test_provenance_is_written_and_complete(loaded, tmp_path):
    path = str(tmp_path / "prov.jsonl")
    loaded.explain("Why?", audience="expert", detail=2, generate=Echo(),
                   provenance_path=path, seed=7, temperature=0.2, num_ctx=8192)
    rec = json.loads(open(path, encoding="utf-8").read().splitlines()[0])
    assert rec["case_id"] == "case_a" and rec["audience"] == "expert" and rec["detail"] == 2
    assert rec["hypothesis_states"]["H03"] == "discarded_by_evidence"
    assert rec["generation"]["seed"] == 7 and rec["generation"]["num_ctx"] == 8192
    assert rec["context"] and rec["prompt"].endswith("ANSWER:") and rec["answer"] == "answer 1"


def test_legacy_hypothesis_context_still_works(loaded):
    ctx = loaded.retrieve_with_graph_context("bottle", k=8, collections=["hypotheses"])
    assert "Hypothesis H0" in ctx and "state:" in ctx
