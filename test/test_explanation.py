"""Tests of the verbalisation policy (levels, detail, audience, interaction, provenance).

Pure Python: no LangChain, no ROS, no Ollama.
"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "graph_rag_ros"))
import explanation as ex  # noqa: E402,I100

STATES = {
    "discarded_by_evidence": {"trust": "refuted", "label": "DISCARDED by the recorded data"},
    "accepted_by_simulation": {"trust": "supported", "label": "ACCEPTED by simulation"},
    "not_supported_by_simulation": {"trust": "open", "label": "SIMULATED WITHOUT SUPPORT"},
    "open_not_simulable": {"trust": "open", "label": "NOT SIMULABLE, still open"},
}
SAMPLE = " Best-fitting sample: x_m = -0.75."
GRAPH = {"edges": [{"source": "Hypothesis_H02", "target": "Mechanism_Push", "relation": "satisfies"}]}


def hyps(detail):
    """The four states, as the three detail files would have them."""
    def item(i, text, state, check=None, p=None):
        d = {"id": i, "type": "hypothesis", "state": state, "text": text, "graph": GRAPH}
        if detail >= 2:
            d["check"] = (check or "") + (SAMPLE if detail == 3 and state != "discarded_by_evidence"
                                          else "")
            if p is not None:
                d["probability"] = p
        return d
    return [
        item("H01", "Undetected bump", "accepted_by_simulation", "accepted, ratio 0.41", 0.1),
        item("H02", "Push on the robot", "not_supported_by_simulation", "ratio 0.93", 1.0),
        item("H03", "A person took the bottle", "discarded_by_evidence", "person at 3.9 m"),
        item("H04", "False loss of the bottle", "open_not_simulable", "no detection model"),
    ]


@pytest.fixture
def case_dir(tmp_path):
    for n in (1, 2, 3):
        (tmp_path / f"hypotheses_detail_{n}.json").write_text(json.dumps(hyps(n)))
    (tmp_path / "conclusion.json").write_text(json.dumps(
        {"id": "conclusion", "decision": "abstained", "text": "SECRET-CONCLUSION"}))
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / "recording.txt").write_text(
        "# how to read\n"
        "t=  0.00 s  START  node robot (robot)\n"
        "t=  0.50 s  STATE  robot: speed=0.5\n"
        "t=  1.90 s  STATE  robot: speed=0.5\n"
        "t=  2.10 s  STATE  robot: speed=0.4\n"
        "t= 11.20 s  EDGE DELETED  robot -RT-> bottle\n")
    return str(tmp_path)


@pytest.fixture
def case(case_dir):
    return ex.load_case(case_dir, STATES)


# --------------------------------------------------------------------------- #
# Case
# --------------------------------------------------------------------------- #
def test_case_levels_and_conclusion_kept_apart(case):
    assert {h.id: h.level for h in case.hypotheses} == {"H01": 3, "H02": 2, "H03": 1, "H04": 2}
    assert case.decision == "abstained"
    assert case.evidence_text and case.case_id


def test_checks_by_detail(case):
    h = case.by_id("H01")
    assert h.check_at(1) is None
    assert "Best-fitting" not in h.check_at(2) and "Best-fitting" in h.check_at(3)


def test_unknown_state_is_an_error(tmp_path):
    (tmp_path / "hypotheses_detail_3.json").write_text(
        json.dumps([{"id": "H1", "text": "x", "state": "made_up"}]))
    with pytest.raises(ValueError, match="unknown state"):
        ex.load_case(str(tmp_path), STATES)


def test_explicit_level_overrides_the_default(tmp_path):
    states = {**STATES, "open_not_simulable": {**STATES["open_not_simulable"], "level": 3}}
    (tmp_path / "hypotheses_detail_3.json").write_text(json.dumps(hyps(3)))
    c = ex.load_case(str(tmp_path), states)
    assert c.by_id("H04").level == 3


def test_missing_case_folder_and_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        ex.load_case(str(tmp_path / "nope"), STATES)
    with pytest.raises(FileNotFoundError):
        ex.load_case(str(tmp_path), STATES)


def test_recording_windows_keep_header_and_group_by_time(case):
    recs = ex.recording_windows(case.evidence_text, window_s=2.0)
    labels = [r[0] for r in recs]
    assert labels[0] == "recording header and initial state"
    assert "recording t=0-2 s" in labels and "recording t=2-4 s" in labels
    t0 = dict(recs)["recording t=0-2 s"]
    assert "t=  0.50" in t0 and "t=  1.90" in t0 and "t=  2.10" not in t0
    assert "DELETED" in dict(recs)["recording t=10-12 s"]


# --------------------------------------------------------------------------- #
# Levels (the ladder)
# --------------------------------------------------------------------------- #
def test_parse_levels():
    assert ex.parse_levels("N1,N3") == (1, 3)
    assert ex.parse_levels([1, "n2", "N4"]) == (1, 2, 4)
    assert ex.parse_levels(None) == ()
    for bad in ("N9", "E4"):          # the information ladder E2..E5 no longer exists
        with pytest.raises(ValueError):
            ex.parse_levels(bad)


def ids(case, levels):
    return [h.id for h in ex.select_hypotheses(case, levels)]


def test_n4_is_the_most_probable_even_if_it_was_not_accepted(case):
    # H02 is the most probable (p=1.0) although it was NOT accepted: that is N4, a selection.
    assert ids(case, "N4") == ["H02"]
    assert set(ids(case, "N1,N4")) == {"H02", "H03"}


def test_all_levels_by_default_and_an_ablation_can_leave_one_out(case):
    assert set(ids(case, None)) == {"H01", "H02", "H03", "H04"}
    assert "H01" not in ids(case, [1, 2, 4])            # without N3


def test_order_is_supported_then_open_then_refuted(case):
    assert ids(case, None) == ["H01", "H02", "H04", "H03"]


def test_most_probable_keeps_ties_and_handles_none():
    a = ex.CaseHypothesis("A", "a", "s", "S", "open", 2, probability=0.5)
    b = ex.CaseHypothesis("B", "b", "s", "S", "open", 2, probability=0.5)
    c = ex.CaseHypothesis("C", "c", "s", "S", "open", 2)
    assert ex.most_probable_ids([a, b, c]) == ["A", "B"]
    assert ex.most_probable_ids([c]) == []


# --------------------------------------------------------------------------- #
# Detail and format
# --------------------------------------------------------------------------- #
def render(case, **kw):
    sel = ex.select_hypotheses(case, kw.get("levels"))
    return ex.render_hypotheses(case, sel, **kw)


def test_detail_grades_add_information(case):
    d1, d2, d3 = (render(case, detail=n) for n in (1, 2, 3))
    assert "ACCEPTED by simulation" in d1 and "Deciding check" not in d1 and "p=" not in d1
    assert "ratio 0.41" in d2 and "Best-fitting" not in d2 and "p=1" in d2
    assert "Best-fitting sample" in d3


def test_probability_can_be_hidden(case):
    assert "p=" not in render(case, detail=3, show_probability=False)


def test_graph_format_is_optional(case):
    assert "Hypothesis graph" not in render(case, detail=3)
    assert "Hypothesis_H02 -[satisfies]-> Mechanism_Push" in render(case, detail=3, use_graphs=True)


def test_each_detail_adds_to_the_previous_one(case):
    d1, d2, d3 = (render(case, detail=n) for n in (1, 2, 3))
    assert "state:" in d1 and "Deciding check" not in d1 and "p=" not in d1      # state only
    assert "Deciding check" in d2 and "ratio 0.93" in d2 and "p=1" in d2         # + the check
    assert "Best-fitting sample" not in d2 and "Best-fitting sample" in d3       # + parameters
    assert d1.count("[Hypothesis") == d2.count("[Hypothesis") == d3.count("[Hypothesis") == 4


# --------------------------------------------------------------------------- #
# Audience, interaction, prompt policy
# --------------------------------------------------------------------------- #
def prompt(case, audience="user", interaction="single", history="", turn=1, detail=3, levels=None):
    prof = ex.audience_profiles()[audience]
    sel = ex.select_hypotheses(case, levels)
    ctx = ex.render_hypotheses(case, sel, detail=detail, show_probability=prof.show_probability)
    return ex.build_prompt(
        context=ctx, question="Why did you lose the bottle?", system_description="a robot",
        audience=prof, interaction=interaction, history=history, turn=turn,
        rules=ex.state_rules(STATES, [h.state for h in sel]),
        probabilities_shown=prof.show_probability and detail >= 2)


def test_same_content_different_wording_per_audience(case):
    u, e = prompt(case, "user"), prompt(case, "expert")
    assert "no technical background" in u and "robotics engineer" in e
    assert "at most 45 words" in u and "at most 260 words" in e
    assert "p=" not in u and "p=1" in e                     # user does not see probabilities
    assert u.split("CONTEXT:")[1].split("QUESTION")[0].count("Hypothesis H0") == 4
    assert "NOT evidence that it is the cause" in e and "NOT evidence" not in u


def test_policy_is_the_same_for_everyone(case):
    for aud in ("user", "expert"):
        p = prompt(case, aud)
        assert "cannot be determined" in p and "A discarded hypothesis is never the cause" in p
        assert "NEVER name it as the cause" in p            # both open states


def test_no_hypotheses_no_state_instructions(case):
    prof = ex.audience_profiles()["expert"]
    bare = ex.build_prompt(context="=== RECORDING ===\nx", question="q", system_description="r",
                           audience=prof, has_hypotheses=False)
    assert "Organize the answer by state" not in bare and "verified before reaching you" not in bare
    assert "robotics engineer" in bare
    with_h = prompt(case, "expert")
    assert "Organize the answer by state" in with_h
    u = prompt(case, "user")
    assert "Lead with the conclusion in one sentence" in u and "can't confirm" in u
    assert "do NOT suggest any hypothesis as the likely cause" in u and "I could rule out A and B, but not C" in u
    assert "must NOT suggest" not in prompt(case, "expert")


def test_state_rules_only_for_states_present(case):
    p = prompt(case, levels=[1])
    assert "DISCARDED by the recorded data" in p and "ACCEPTED by simulation': verified" not in p


def test_conclusion_is_never_in_the_prompt(case):
    assert "SECRET-CONCLUSION" not in prompt(case)


def test_follow_up_prompt_has_history_and_asks_not_to_repeat(case):
    first = prompt(case, interaction="follow_up")
    assert "This is a conversation" in first and "CONVERSATION SO FAR" not in first
    nxt = prompt(case, interaction="follow_up", history="Person: q1\nYou: a1", turn=2)
    assert "CONVERSATION SO FAR:\nPerson: q1\nYou: a1" in nxt
    assert "FOLLOW-UP QUESTION (turn 2)" in nxt
    assert "CONVERSATION SO FAR" not in prompt(case, interaction="single", history="x")


def test_unknown_interaction_and_audience_overrides():
    with pytest.raises(ValueError):
        ex.build_prompt(context="", question="q", system_description="r",
                        audience=ex.DEFAULT_AUDIENCES["user"], interaction="chat")
    profiles = ex.audience_profiles({"user": {"max_words": 40},
                                     "child": {"instruction": "Simple.", "max_words": 30}})
    assert profiles["user"].max_words == 40 and profiles["user"].instruction
    assert profiles["child"].max_words == 30
    with pytest.raises(ValueError):
        ex.audience_profiles({"user": {"verbosity": 3}})


def test_session_keeps_the_last_turns():
    s = ex.ExplanationSession("s")
    for i in range(8):
        s.add(f"q{i}", f"a{i}")
    h = s.history_text(max_turns=2)
    assert "q6" in h and "q7" in h and "q5" not in h


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
def test_provenance_roundtrip(tmp_path):
    rec = ex.ExplanationRecord(
        case_id="c", question="q", answer="a", audience="user", interaction="single", turn=1,
        session_id=None, detail=3, levels=[4], collections=["hypotheses"],
        use_hypothesis_graphs=False, hypothesis_ids=["H02"], hypothesis_states={"H02": "s"},
        context="ctx", prompt="p", model="m", generation={"seed": 0}, case_decision="abstained")
    path = str(tmp_path / "out" / "prov.jsonl")
    ex.append_jsonl(path, rec)
    ex.append_jsonl(path, rec)
    lines = open(path, encoding="utf-8").read().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["case_decision"] == "abstained"


def test_prompt_does_not_tell_the_model_that_the_robot_ignores_the_cause():
    """That sentence made the generator doubt an ACCEPTED cause (a real failure); keep it out."""
    prompt = ex.build_prompt(context="ctx", question="q", system_description="a robot",
                             audience=ex.DEFAULT_AUDIENCES["user"], rules="  - 'x': y.")
    assert "not known to the robot" not in prompt
    assert "Do not invent a cause" in prompt
    assert "first look at them" in prompt


# --------------------------------------------------------------------------- #
# Case layout
# --------------------------------------------------------------------------- #
def test_spanish_file_names_are_also_accepted(tmp_path, case_dir):
    import shutil
    dest = tmp_path / "es"
    dest.mkdir()
    for n in (1, 2, 3):
        shutil.copy(os.path.join(case_dir, f"hypotheses_detail_{n}.json"),
                    dest / f"hipotesis_detalle_{n}.json")
    shutil.copy(os.path.join(case_dir, "conclusion.json"), dest / "conclusion.json")
    (dest / "evidencia").mkdir()
    shutil.copy(os.path.join(case_dir, "evidence", "recording.txt"), dest / "evidencia" / "registro.txt")
    c = ex.load_case(str(dest), STATES)
    assert len(c.hypotheses) == 4 and c.decision == "abstained" and c.evidence_text


def test_custom_layout(tmp_path, case_dir):
    import shutil
    dest = tmp_path / "custom"
    dest.mkdir()
    for n in (1, 2, 3):
        shutil.copy(os.path.join(case_dir, f"hypotheses_detail_{n}.json"), dest / f"h{n}.json")
    shutil.copy(os.path.join(case_dir, "conclusion.json"), dest / "result.json")
    with pytest.raises(FileNotFoundError):
        ex.load_case(str(dest), STATES)                       # the defaults do not match
    c = ex.load_case(str(dest), STATES, layout={"detail": "h{n}.json", "conclusion": "result.json"})
    assert len(c.hypotheses) == 4 and c.decision == "abstained" and c.evidence_text is None
    with pytest.raises(ValueError, match="unknown case layout"):
        ex.CaseLayout.from_any({"colour": "x"})
