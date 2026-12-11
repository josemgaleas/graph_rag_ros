# Copyright (c) 2025 José Galeas Merchán
# Copyright (c) 2025 Grupo Avispa, DTE, Universidad de Málaga
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Explaining an event whose cause is not known: what to read, and for whom.

Pure Python (no LangChain, no ROS), so it can be tested and reused on its own.
It implements one verbalisation policy for every detail and audience. The explanation starts
from the *whole* outcome of the diagnosis (every hypothesis, in every state) and the
only thing that varies is **how much is said about each hypothesis** (the ``detail``):

* **Case**: the hypotheses of one episode (one file per amount of detail), the
  case conclusion (kept apart: it is the expected answer, used only to evaluate, never
  part of the prompt) and the recording of the episode. The file names are a ``layout``
  (see :class:`CaseLayout`); the defaults are English names, and the Spanish names
  ``hipotesis_detalle_N.json`` / ``evidencia/registro.txt`` are also accepted.
* **Detail** of each hypothesis, each grade adding to the previous one:
  ``1`` its state (what happened to it), ``2`` + the check that decided it (the datum
  that discarded it, or what its simulation gave against the simulation with no cause
  added), ``3`` + the parameters of the simulated cause (place and size of a bump,
  strength of a push).
* **Classes** of hypothesis (the cascade, used to read and to score, never to hide
  anything from the generator): ``N1`` discarded by the recorded evidence; ``N2``
  simulated without being accepted, or not simulable; ``N3`` accepted; ``N4`` the
  most probable one by ``probability`` (a selection, not a state; it can be false).
  ``levels`` can still restrict what is read, for ablations; the default is all.
* **Audience** (``user`` / ``expert``) and **interaction** (``single`` turn or
  ``follow_up`` conversation): the same content rendered differently.
* **Provenance**: every answer is stored with the exact context and prompt.

The package never judges a hypothesis nor an answer: states come verified from upstream,
and measuring the quality of an answer is outside this module.
"""

import glob
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Levels and detail
# --------------------------------------------------------------------------- #
LEVEL_NAMES = {1: "N1", 2: "N2", 3: "N3", 4: "N4"}
N4 = 4
DETAILS = (1, 2, 3)

# Level of each state (N4 is a selection by probability, never a state level).
# Overridable per state with a ``level`` key in ``hypothesis_states``.
# ``accepted_by_simulation`` is N3 ("the cause is X"), not N2, because otherwise N3 would
# be empty for these states.
DEFAULT_STATE_LEVELS = {
    "discarded_by_evidence": 1,
    "discarded_by_simulation": 2,
    "not_supported_by_simulation": 2,
    "open_not_simulable": 2,
    "accepted_by_simulation": 3,
    "accepted": 3,
}
_TRUST_LEVEL = {"refuted": 1, "open": 2, "supported": 3}



@dataclass(frozen=True)
class CaseLayout:
    """File names inside a case folder (first match wins). ``{n}`` is the detail (1..3)."""

    detail: Tuple[str, ...] = ("hypotheses_detail_{n}.json", "hipotesis_detalle_{n}.json")
    conclusion: Tuple[str, ...] = ("conclusion.json",)
    evidence: Tuple[str, ...] = ("evidence/recording.txt", "evidencia/registro.txt")

    @classmethod
    def from_any(cls, spec: Any) -> "CaseLayout":
        """A layout from ``None`` (defaults), a :class:`CaseLayout` or a mapping with any of
        ``detail`` / ``conclusion`` / ``evidence`` (a name or a list of names)."""
        if spec is None:
            return cls()
        if isinstance(spec, cls):
            return spec
        unknown = set(spec) - {"detail", "conclusion", "evidence"}
        if unknown:
            raise ValueError(f"unknown case layout keys {sorted(unknown)}")
        base = cls()
        pick = lambda key: (tuple([spec[key]] if isinstance(spec[key], str) else spec[key])  # noqa: E731
                            if key in spec else getattr(base, key))
        return cls(detail=pick("detail"), conclusion=pick("conclusion"), evidence=pick("evidence"))


def parse_levels(levels: Any) -> Tuple[int, ...]:
    """Normalize ``[1, "N2", ...]`` / ``"N1,N3"`` to level numbers."""
    if levels is None:
        return ()
    if isinstance(levels, (str, int)):
        levels = [p for p in str(levels).replace(";", ",").split(",") if p.strip()]
    out: List[int] = []
    for item in levels:
        s = str(item).strip().upper()
        m = re.fullmatch(r"N?([1-4])", s)
        if not m:
            raise ValueError(f"unknown hypothesis level {item!r}; use N1..N4")
        out.append(int(m.group(1)))
    return tuple(dict.fromkeys(out))


def state_level(state: str, trust: str, explicit: Optional[int] = None) -> int:
    """Level (1..3) of a state: explicit ``level`` > default table > by trust."""
    if explicit in (1, 2, 3):
        return int(explicit)
    return DEFAULT_STATE_LEVELS.get(state, _TRUST_LEVEL.get(trust, 2))


# --------------------------------------------------------------------------- #
# Case
# --------------------------------------------------------------------------- #
@dataclass
class CaseHypothesis:
    """One hypothesis of a case, with its text at every available detail."""

    id: str
    text: str
    state: str
    label: str
    trust: str
    level: int
    type: str = "hypothesis"
    probability: Optional[float] = None
    graph: Optional[Dict[str, Any]] = None
    # detail (1..3) -> deciding check (None at detail 1 or when the file has none)
    checks: Dict[int, Optional[str]] = field(default_factory=dict)

    def check_at(self, detail: int) -> Optional[str]:
        """Check at ``detail``; falls back to the closest lower detail available."""
        for d in range(min(max(detail, 1), 3), 0, -1):
            if self.checks.get(d):
                return self.checks[d]
        return None


@dataclass
class Case:
    """The hypotheses, conclusion and recording of one episode."""

    case_id: str
    hypotheses: List[CaseHypothesis]
    conclusion: Optional[Dict[str, Any]] = None
    evidence_text: Optional[str] = None
    directory: Optional[str] = None

    def by_id(self, hyp_id: str) -> Optional[CaseHypothesis]:
        return next((h for h in self.hypotheses if h.id == hyp_id), None)

    @property
    def decision(self) -> Optional[str]:
        """``accepted`` / ``abstained`` (for scoring only; never given to the generator)."""
        return (self.conclusion or {}).get("decision")


def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _first_existing(directory: str, patterns: Sequence[str], **fmt: Any) -> Optional[str]:
    for pat in patterns:
        path = os.path.join(directory, pat.format(**fmt))
        if os.path.isfile(path):
            return path
    return None


def load_case(directory: str, states: Dict[str, Dict[str, Any]],
              case_id: Optional[str] = None, layout: Any = None) -> Case:
    """Read a case folder.

    Expected files (names in ``layout``; by default ``hypotheses_detail_{1,2,3}.json``,
    the same hypotheses with more and more detail, ``conclusion.json`` and
    ``evidence/recording.txt``, or their Spanish equivalents). Only one detail file is required; the richest one
    gives the probabilities and the graphs. An unknown ``state`` is an error: the
    package does not guess how to treat a state it has not been told about.
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"case folder '{directory}' does not exist")
    lay = CaseLayout.from_any(layout)
    detail_items: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for n in DETAILS:
        path = _first_existing(directory, lay.detail, n=n)
        if path:
            payload = _read_json(path)
            payload = payload if isinstance(payload, list) else [payload]
            detail_items[n] = {str(it["id"]): it for it in payload if it.get("id")}
    if not detail_items:
        raise FileNotFoundError(
            f"no detail file ({', '.join(lay.detail)}) in '{directory}'")
    richest = detail_items[max(detail_items)]

    hyps: List[CaseHypothesis] = []
    for hid, item in richest.items():
        state = item.get("state")
        if state not in states:
            raise ValueError(f"case '{directory}': hypothesis {hid} has unknown state "
                             f"{state!r}; valid states: {list(states)}")
        spec = states[state]
        hyps.append(CaseHypothesis(
            id=hid, text=str(item.get("text", "")).strip(), state=state,
            label=str(spec.get("label") or state.upper()), trust=spec["trust"],
            level=state_level(state, spec["trust"], spec.get("level")),
            type=str(item.get("type", "hypothesis")),
            probability=(float(item["probability"]) if item.get("probability") is not None
                         else None),
            graph=item.get("graph"),
            checks={n: (items[hid].get("check") if hid in items else None)
                    for n, items in detail_items.items()}))

    conclusion = None
    cpath = _first_existing(directory, lay.conclusion)
    if cpath:
        conclusion = _read_json(cpath)
    evidence_text = None
    epath = _first_existing(directory, lay.evidence)
    if epath:
        with open(epath, encoding="utf-8") as fh:
            evidence_text = fh.read()
    return Case(case_id=case_id or os.path.basename(os.path.normpath(directory)),
                hypotheses=hyps, conclusion=conclusion, evidence_text=evidence_text,
                directory=directory)


_TIME_RE = re.compile(r"^t=\s*([0-9]+(?:\.[0-9]+)?)\s*s\b")


def recording_windows(text: str, window_s: float = 2.0) -> List[Tuple[str, str]]:
    """Split a recording into ``(label, text)`` records, one per time window.

    The ``#`` header (how to read the recording) and the ``START`` lines (t=0) are
    one record; every following line goes to the window ``[a, a + window_s)`` of its
    time. Windows keep events and states together, unlike a split every N chars.
    """
    header: List[str] = []
    buckets: Dict[int, List[str]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#") or " START " in line:
            header.append(line)
            continue
        m = _TIME_RE.match(line)
        idx = int(float(m.group(1)) // window_s) if m else (max(buckets) if buckets else 0)
        buckets.setdefault(idx, []).append(line)
    out: List[Tuple[str, str]] = []
    if header:
        out.append(("recording header and initial state", "\n".join(header)))
    for idx in sorted(buckets):
        a, b = idx * window_s, (idx + 1) * window_s
        out.append((f"recording t={a:g}-{b:g} s",
                    f"[Recording of the robot, t = {a:g}-{b:g} s]\n" + "\n".join(buckets[idx])))
    return out


# --------------------------------------------------------------------------- #
# Selecting and rendering hypotheses
# --------------------------------------------------------------------------- #
def most_probable_ids(hyps: Sequence[CaseHypothesis]) -> List[str]:
    """Ids with the highest ``probability`` (ties kept); empty if none has one."""
    probs = [h.probability for h in hyps if h.probability is not None]
    if not probs:
        return []
    top = max(probs)
    return [h.id for h in hyps if h.probability is not None and h.probability == top]


def select_hypotheses(case: Case, levels: Any = None) -> List[CaseHypothesis]:
    """Hypotheses visible at ``levels`` (``None`` / empty = all of them).

    A hypothesis is visible if its own level is selected, or if N4 is selected and it
    is (one of) the most probable of the case. Order: supported first, then open,
    then refuted; within each group by probability (high first), then id.
    """
    wanted = parse_levels(levels)
    if not wanted:
        chosen = list(case.hypotheses)
    else:
        top = set(most_probable_ids(case.hypotheses)) if N4 in wanted else set()
        chosen = [h for h in case.hypotheses if h.level in wanted or h.id in top]
    order = {"supported": 0, "open": 1, "refuted": 2}
    return sorted(chosen, key=lambda h: (order.get(h.trust, 1),
                                         -(h.probability if h.probability is not None else -1),
                                         h.id))


def render_hypotheses(case: Case, selected: Sequence[CaseHypothesis], *,
                      detail: int = 3, levels: Any = None, show_probability: bool = True,
                      use_graphs: bool = False, max_graph_edges: int = 30) -> str:
    """The hypothesis section of the context, at a given detail.

    Detail 1 shows each hypothesis with its state; 2 adds its probability (if the audience
    sees it) and the deciding check; 3 adds, inside the check, the parameters of the
    simulated cause. The check text of each detail comes from its own file.
    """
    detail = min(max(int(detail), 1), 3)
    blocks: List[str] = []
    for h in selected:
        head = f"{h.type.capitalize()} {h.id} | state: {h.label}"
        if show_probability and detail >= 2 and h.probability is not None:
            head += f" | p={h.probability:g}"
        block = f"- [{head}] {h.text}\n"
        check = h.check_at(detail) if detail >= 2 else None
        if check:
            block += f"  [Deciding check]: {check}\n"
        if use_graphs and h.graph and h.graph.get("edges"):
            edges = h.graph["edges"][:max_graph_edges]
            block += (f"  [Hypothesis graph {h.id} (state: {h.label})]: "
                      + "; ".join(f"{e['source']} -[{e.get('relation', 'DEPENDS_ON')}]-> "
                                  f"{e['target']}" for e in edges) + ".\n")
        blocks.append(block)
    return "\n".join(blocks)


# --------------------------------------------------------------------------- #
# Audience and interaction
# --------------------------------------------------------------------------- #
@dataclass
class AudienceProfile:
    """How the same content is written for one kind of reader."""

    name: str
    instruction: str
    max_words: int
    show_probability: bool = True
    # Added only when the context has hypotheses (otherwise it would invite the model to
    # invent states and causes it was never given).
    hypotheses_instruction: str = ""


DEFAULT_AUDIENCES: Dict[str, AudienceProfile] = {
    "user": AudienceProfile(
        name="user", max_words=45, show_probability=False,
        instruction=(
            "You are talking to a person with no technical background. Speak in the first "
            "person, in short plain sentences. Never write identifiers (H01, H02...), times, "
            "sensor values, formulas or names of internal records. Lead with the conclusion in "
            "one sentence. If the context does not establish the cause, say so plainly instead "
            "of guessing."),
        hypotheses_instruction=(
            "The conclusion depends only on the states: first look at them. If a cause is marked ACCEPTED, say it "
            "was the cause, in plain words (for example: \"It was an undetected bump on the "
            "path\"); never say you cannot confirm it and never list it as something you "
            "could not rule out. You may add one short sentence \"I could rule out A and B\" "
            "with only causes marked DISCARDED. If no cause is marked ACCEPTED, start with a "
            "graceful \"I can't confirm what caused it\" and do NOT suggest any hypothesis as "
            "the likely cause, whatever its probability; then add at most one short sentence "
            "like \"I could rule out A and B, but not C\": after \"rule out\" put only causes "
            "marked DISCARDED, and after \"but not\" only causes that are undecided (marked "
            "SIMULATED WITHOUT SUFFICIENT SUPPORT or NOT SIMULABLE); leave out a part that has "
            "no causes. Give no more detail unless the person asks.")),
    "expert": AudienceProfile(
        name="expert", max_words=260, show_probability=True,
        instruction=(
            "You are talking to a robotics engineer. Be technical and precise: cite the "
            "recorded values (with their times) you rely on."),
        hypotheses_instruction=(
            "Cite the hypothesis identifiers. Add the deciding check (with its values and "
            "thresholds) and the simulation parameters only for the hypotheses whose context "
            "gives them; never supply a check, a value or a parameter that the context does "
            "not contain. Organize the answer by state: accepted, simulated without sufficient "
            "support, not simulable, discarded by the recorded data.")),
}

INTERACTIONS = ("single", "follow_up")


def audience_profiles(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, AudienceProfile]:
    """Default profiles updated with ``{name: {instruction, max_words, show_probability}}``."""
    out = {k: AudienceProfile(**asdict(v)) for k, v in DEFAULT_AUDIENCES.items()}
    for name, spec in (overrides or {}).items():
        base = out.get(name) or AudienceProfile(name=name, instruction="", max_words=150)
        spec = dict(spec or {})
        unknown = set(spec) - {"instruction", "max_words", "show_probability",
                               "hypotheses_instruction"}
        if unknown:
            raise ValueError(f"audience '{name}': unknown keys {sorted(unknown)}")
        out[name] = AudienceProfile(
            name=name, instruction=str(spec.get("instruction", base.instruction)),
            max_words=int(spec.get("max_words", base.max_words)),
            show_probability=bool(spec.get("show_probability", base.show_probability)),
            hypotheses_instruction=str(spec.get("hypotheses_instruction",
                                                base.hypotheses_instruction)))
    return out


@dataclass
class ExplanationSession:
    """The turns of one conversation (for ``interaction='follow_up'``)."""

    session_id: str
    turns: List[Tuple[str, str]] = field(default_factory=list)

    def add(self, question: str, answer: str) -> None:
        self.turns.append((question, answer))

    def history_text(self, max_turns: int = 6) -> str:
        return "\n".join(f"Person: {q}\nYou: {a}" for q, a in self.turns[-max_turns:])


def state_rules(states: Dict[str, Dict[str, Any]], present: Sequence[str]) -> str:
    """One prompt line per state that appears in the context, by its trust level."""
    how = {
        "supported": "verified as valid: you may name it as the cause, citing the check "
                     "behind it",
        "refuted": "ruled out: NEVER present it as the cause; if it matters, say it was "
                   "discarded and why",
        "open": "undecided: say that it remains open or could not be confirmed; NEVER name "
                "it as the cause, whatever its probability, and NEVER say it was ruled out or "
                "discarded (only causes marked DISCARDED were ruled out)",
    }
    seen = {}
    for s in present:
        if s in states:
            seen[states[s]["label"]] = how[states[s]["trust"]]
    return "\n".join(f"  - '{label}': {text}." for label, text in seen.items())


def build_prompt(*, context: str, question: str, system_description: str,
                 audience: AudienceProfile, interaction: str = "single",
                 history: str = "", rules: str = "", probabilities_shown: bool = False,
                 has_hypotheses: bool = True, turn: int = 1) -> str:
    """The single prompt policy, plus the audience / interaction block."""
    if interaction not in INTERACTIONS:
        raise ValueError(f"interaction must be one of {INTERACTIONS}, got {interaction!r}")
    lines = [
        f"You are the explanation engine of {system_description}.",
        "Explain WHY the event in the question happened, using ONLY the context below. Do "
        "not invent a cause.",
        "Name a cause only if the context supports it as accepted. If it does not, say clearly "
        "that the cause cannot be determined, and say what was ruled out and what remains open.",
    ]
    if has_hypotheses and rules.strip():
        lines.append(
            "The hypotheses in the context were verified before reaching you. Report the state "
            "of each one faithfully; never upgrade, downgrade or re-judge it. A discarded "
            "hypothesis is never the cause. Treat each state as follows:\n" + rules)
    if probabilities_shown:
        lines.append(
            "A probability p is relative to the simulated causes only. A high p on a hypothesis "
            "that was not accepted is NOT evidence that it is the cause: what decides is its "
            "state and its deciding check.")
    lines.append(audience.instruction)
    if has_hypotheses and audience.hypotheses_instruction:
        lines.append(audience.hypotheses_instruction)
    limit = f"Use at most {audience.max_words} words."
    if interaction == "follow_up":
        lines.append(
            "This is a conversation. Answer only what was asked, without repeating what you "
            "already said; add the extra detail the person asks for, taken only from the "
            "context. If the context has nothing more on it, say so. " + limit)
    else:
        lines.append("Answer in a single complete message. " + limit)
    prompt = "\n".join(lines) + f"\n\nCONTEXT:\n{context}\n\n"
    if interaction == "follow_up" and history:
        prompt += f"CONVERSATION SO FAR:\n{history}\n\n"
    label = "QUESTION" if turn <= 1 or interaction == "single" else f"FOLLOW-UP QUESTION (turn {turn})"
    return prompt + f"{label}: {question}\n\nANSWER:"


# --------------------------------------------------------------------------- #
# Provenance
# --------------------------------------------------------------------------- #
@dataclass
class ExplanationRecord:
    """Everything needed to audit one answer: what was read, what was asked, what came out."""

    case_id: Optional[str]
    question: str
    answer: str
    audience: str
    interaction: str
    turn: int
    session_id: Optional[str]
    detail: int
    levels: List[int]
    collections: List[str]
    use_hypothesis_graphs: bool
    hypothesis_ids: List[str]
    hypothesis_states: Dict[str, str]
    context: str
    prompt: str
    model: str
    generation: Dict[str, Any]
    case_decision: Optional[str]      # for the outcome matrix; never part of the prompt
    timestamp: float = field(default_factory=time.time)
    tags: Dict[str, Any] = field(default_factory=dict)   # free labels (condition, run key...)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def append_jsonl(path: str, record: ExplanationRecord) -> None:
    """Append a record as one JSON line (creates the folder)."""
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def clean_answer(text: str) -> str:
    """Strip the reasoning block some models (qwen3) prepend, and surrounding blanks."""
    return _THINK_RE.sub("", text or "").strip()


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


Generator = Callable[[str], str]
