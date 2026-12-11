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

"""Source-agnostic GraphRAG engine for generating explanations.

The engine stores heterogeneous inputs in separate Chroma collections ("sources")
and builds a labelled context from them for an LLM. A source declares:

* ``role``: how its content is presented and trusted

  - ``evidence``   observations of what happened (e.g. ROS logs);
  - ``reference``  background knowledge (e.g. a database of people);
  - ``hypothesis`` explanations that were *already verified upstream* and arrive
    with a state (accepted / discarded by evidence / decided by simulation...).

* ``graph``: an optional adapter linking its records to a knowledge graph
  (``ros_nodes``: ROS node/function/log graph seeded from an ontology; ``none``).
* ``text_template``: how a record becomes the text that is indexed.

With the default configuration (a ``logs`` evidence source using the ``ros_nodes``
adapter plus an empty ``hypotheses`` source) the behaviour for a ROS-only setup is
the one the package always had.
"""

import hashlib
import json
import logging
import os
import re
import csv
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import networkx as nx
try:                      # only needed to export the HTML graph
    from pyvis.network import Network
except ImportError:       # pragma: no cover
    Network = None

from langchain_chroma.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama

# Built-in robot ontology. Works both as an installed package
# (``graph_rag_ros.graph_rag_ros``) and when this directory is put on sys.path
# (offline evaluation harness, scripts/).
try:
    from .ontology import RobotOntology
    from . import explanation as expl
except ImportError:  # pragma: no cover
    from ontology import RobotOntology
    import explanation as expl

# Optional ontological reasoning layer (GraphDB + SOMA/OCRA pruned ontology).
# Guarded so the node keeps working if GraphDB / its client is unavailable.
try:
    from .graphdb_client import GraphDBClient
except ImportError:  # pragma: no cover
    try:
        from graphdb_client import GraphDBClient
    except ImportError:
        GraphDBClient = None  # type: ignore

# Configuration Defaults
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_REFINEMENT_MODEL = "llama3"
DEFAULT_CHROMA_PATH = "chroma_db"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_SYSTEM_DESCRIPTION = "an autonomous robot running ROS2"
DEFAULT_GRAPH_ROOT = "Robot"

# Names of the two sources of the default (ROS) configuration.
LOGS = "logs"
HYPOTHESES = "hypotheses"

ROLE_EVIDENCE = "evidence"
ROLE_REFERENCE = "reference"
ROLE_HYPOTHESIS = "hypothesis"
ROLES = (ROLE_EVIDENCE, ROLE_REFERENCE, ROLE_HYPOTHESIS)

GRAPH_ROS = "ros_nodes"
GRAPH_NONE = "none"
GRAPH_ADAPTERS = (GRAPH_ROS, GRAPH_NONE)

HYPOTHESIS_SOURCE_TYPES = ("hypothesis", "simulation")
TRUST_LEVELS = ("supported", "refuted", "open")
UNSPECIFIED_STATE = "unspecified"
_MAX_GRAPH_EDGES_IN_CONTEXT = 30

# How a ROS log becomes indexed text, and the defaults used when a field is absent.
ROS_LOG_TEMPLATE = (
    "ROS2 Log from Node: {node_name} -> Under Scope: {node_function}. "
    "Severity level: {log_level}. Payload message: {text}")
ROS_DEFAULTS = {"node_name": "Unknown_Node", "node_function": "Unknown_Function",
                "log_level": "INFO"}

# Hypothesis states. Configurable: ``label`` is shown to the LLM, ``trust`` decides
# how it may be used (supported: usable in the explanation; refuted: ruled out, never
# the cause; open: undecided, only a possibility). Insertion order = display order.
DEFAULT_HYPOTHESIS_STATES: Dict[str, Dict[str, str]] = {
    "accepted": {"trust": "supported", "label": "ACCEPTED"},
    "accepted_by_simulation": {"trust": "supported", "label": "ACCEPTED by simulation"},
    "discarded_by_simulation": {"trust": "refuted", "label": "DISCARDED by simulation"},
    "discarded_by_evidence": {"trust": "refuted",
                              "label": "DISCARDED by the observed evidence"},
}

_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,510}[A-Za-z0-9]$")


class _SafeDict(dict):
    """``str.format_map`` helper: missing placeholders become empty strings."""

    def __missing__(self, key: str) -> str:
        return ""


@dataclass
class SourceConfig:
    """Declaration of one input source (one Chroma collection)."""

    name: str
    role: str = ROLE_EVIDENCE
    graph: str = GRAPH_NONE
    collection: Optional[str] = None      # Chroma collection name (default: ``name``)
    title: Optional[str] = None           # section header in the LLM context
    text_template: str = "{text}"         # record -> indexed text
    directory: Optional[str] = None       # optional folder loaded at startup

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a source needs a non-empty 'name'")
        self.name = self.name.strip()
        if self.role not in ROLES:
            raise ValueError(f"source '{self.name}': role must be one of {ROLES}, got {self.role!r}")
        if self.graph not in GRAPH_ADAPTERS:
            raise ValueError(f"source '{self.name}': graph must be one of {GRAPH_ADAPTERS}, "
                             f"got {self.graph!r}")
        self.collection = self.collection or self.name
        if not _COLLECTION_NAME_RE.match(self.collection):
            raise ValueError(
                f"source '{self.name}': invalid Chroma collection name {self.collection!r} "
                "(3-512 chars: letters, digits, '.', '_', '-'; start/end alphanumeric)")
        if not self.title:
            self.title = {
                ROLE_EVIDENCE: f"OBSERVED EVIDENCE ({self.name})",
                ROLE_REFERENCE: f"REFERENCE KNOWLEDGE ({self.name}; background, "
                                "not observations of this event)",
                ROLE_HYPOTHESIS: "HYPOTHESES / SIMULATIONS (already verified upstream; "
                                 "the state of each one is given)",
            }[self.role]

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SourceConfig":
        known = {"name", "role", "graph", "collection", "title", "text_template", "directory"}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown source keys {sorted(unknown)}; valid keys: {sorted(known)}")
        return cls(**data)


def default_sources() -> List[SourceConfig]:
    """The classic ROS configuration: ROS logs (+ an initially empty hypotheses source).

    The logs collection keeps LangChain's default Chroma name so databases
    persisted before sources existed stay readable.
    """
    return [
        SourceConfig(LOGS, role=ROLE_EVIDENCE, graph=GRAPH_ROS, collection="langchain",
                     title="OBSERVED EVIDENCE (logs from the robot)",
                     text_template=ROS_LOG_TEMPLATE),
        SourceConfig(HYPOTHESES, role=ROLE_HYPOTHESIS, graph=GRAPH_NONE,
                     collection="hypotheses"),
    ]


def normalize_hypothesis_states(states: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    """Validate a state vocabulary: ``{state: {"trust": ..., "label": ...}}``."""
    if states is None:
        return {k: dict(v) for k, v in DEFAULT_HYPOTHESIS_STATES.items()}
    out: Dict[str, Dict[str, str]] = {}
    for name, spec in states.items():
        if isinstance(spec, str):
            spec = {"trust": spec}
        trust = (spec or {}).get("trust")
        if trust not in TRUST_LEVELS:
            raise ValueError(f"state '{name}': trust must be one of {TRUST_LEVELS}, got {trust!r}")
        out[str(name)] = {"trust": trust, "label": str(spec.get("label") or str(name).upper())}
        level = spec.get("level")
        if level is not None:   # optional: N1..N3 of the verbalisation ladder
            if level not in (1, 2, 3):
                raise ValueError(f"state '{name}': level must be 1, 2 or 3, got {level!r}")
            out[str(name)]["level"] = int(level)
    if not out:
        raise ValueError("the hypothesis state vocabulary cannot be empty")
    return out


def load_config_file(path: str) -> Dict[str, Any]:
    """Read a YAML or JSON configuration file into a dict."""
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    if path.lower().endswith(".json"):
        data = json.loads(raw)
    else:
        try:
            import yaml
        except ImportError:  # JSON is a subset of YAML
            data = json.loads(raw)
        else:
            data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the top level must be a mapping")
    return data


class _DictOntology:
    """Ontology defined by a plain dict (``components``, ``nodes``, ``dependencies``)."""

    def __init__(self, spec: Optional[Dict[str, Any]] = None) -> None:
        spec = spec or {}
        self.root = spec.get("root", DEFAULT_GRAPH_ROOT)
        self._components = list(spec.get("components", []))
        self._nodes = dict(spec.get("nodes", {}))
        self._deps = [tuple(d) for d in spec.get("dependencies", [])]

    def get_static_components(self) -> List[str]:
        return self._components

    def get_static_nodes(self) -> Dict[str, str]:
        return self._nodes

    def get_static_dependencies(self) -> List[Tuple[str, str]]:
        return self._deps


class _HybridIndex:
    """One Chroma collection plus its in-memory BM25 index, fused 40/60.

    The BM25 side lives only in memory, so it is rebuilt from the persisted
    collection at construction time (``load_existing``).
    """

    def __init__(self, store: Any, logger: logging.Logger) -> None:
        self.store = store
        self.logger = logger
        self.documents: List[Document] = []
        self.bm25: Optional[BM25Retriever] = None
        self.ensemble: Optional[EnsembleRetriever] = None

    def load_existing(self) -> int:
        """Reload every persisted chunk so BM25/ensemble work after a restart."""
        try:
            data = self.store.get(include=["documents", "metadatas"])
        except Exception as e:  # pragma: no cover - defensive
            self.logger.warning(f"Could not reload persisted collection: {e}")
            return 0
        texts = data.get("documents") or []
        metas = data.get("metadatas") or []
        self.documents = [
            Document(page_content=t, metadata=dict(m or {}))
            for t, m in zip(texts, metas)
        ]
        self.refresh()
        return len(self.documents)

    def add(self, chunks: List[Document], ids: Optional[List[str]] = None) -> None:
        if ids:
            self.store.add_documents(chunks, ids=ids)
        else:
            self.store.add_documents(chunks)
        self.documents.extend(chunks)
        self.refresh()

    def remove_where(self, key: str, value: Any) -> int:
        """Delete every chunk whose metadata ``key`` equals ``value``."""
        got = self.store.get(where={key: value})
        ids = got.get("ids") or []
        if ids:
            self.store.delete(ids=ids)
        self.documents = [d for d in self.documents if d.metadata.get(key) != value]
        self.refresh()
        return len(ids)

    def refresh(self) -> None:
        """Rebuild the hybrid retriever over the current documents."""
        if not self.documents:
            self.bm25 = None
            self.ensemble = None
            return
        try:
            bm25 = BM25Retriever.from_documents(self.documents)
            chroma_retriever = self.store.as_retriever(search_kwargs={"k": 3})
            self.bm25 = bm25
            self.ensemble = EnsembleRetriever(
                retrievers=[bm25, chroma_retriever], weights=[0.4, 0.6])
        except Exception as e:
            self.logger.warning(f"Error updating active hybrid retrievers: {e}")

    def invoke(self, query: str, where: Optional[Dict[str, List[Any]]] = None) -> List[Document]:
        """Hybrid retrieval, optionally restricted to documents whose metadata
        ``key`` is in the allowed values (``where = {key: [values]}``)."""
        if not self.ensemble:
            return []
        if not where:
            return self.ensemble.invoke(query)
        allowed = {key: [v for v in vals] for key, vals in where.items() if vals}
        docs = [d for d in self.documents
                if all(d.metadata.get(key) in vals for key, vals in allowed.items())]
        if not docs:
            return []
        bm25 = BM25Retriever.from_documents(docs)
        clauses = [{key: {"$in": vals}} for key, vals in allowed.items()]
        chroma_filter = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        try:
            chroma = self.store.as_retriever(search_kwargs={"k": 3, "filter": chroma_filter})
            return EnsembleRetriever(retrievers=[bm25, chroma], weights=[0.4, 0.6]).invoke(query)
        except Exception as e:
            self.logger.warning(f"Filtered vector search failed ({e}); using keyword search only.")
            return bm25.invoke(query)


def _clean_metadata(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Chroma metadata must be scalar: drop ``None`` and stringify everything else."""
    out: Dict[str, Any] = {}
    for k, v in meta.items():
        if v is None:
            continue
        out[str(k)] = v if isinstance(v, (str, int, float, bool)) else str(v)
    return out


class RAGServer:
    """Manages the hybrid vector indices (one per source) and the knowledge graph."""

    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        refinement_model_name: str = DEFAULT_REFINEMENT_MODEL,
        chroma_path: str = DEFAULT_CHROMA_PATH,
        graphdb_config: Optional[Dict[str, Any]] = None,
        logger: Optional[logging.Logger] = None,
        embeddings: Optional[Any] = None,
        hypothesis_graphs_path: Optional[str] = None,
        sources: Optional[List[Any]] = None,
        hypothesis_states: Optional[Dict[str, Any]] = None,
        ontology: Any = None,
        system_description: str = DEFAULT_SYSTEM_DESCRIPTION,
        audiences: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialize embeddings, sources, vector space and the knowledge graph.

        Parameters
        ----------
        embedding_model_name : str
            The transformer model for dense embeddings.
        refinement_model_name : str
            The local LLM used to write the explanation.
        chroma_path : str
            The persistent folder for Chroma vectors.
        graphdb_config : Optional[Dict[str, Any]]
            If provided and ``enabled`` is True, connects to a GraphDB repository
            holding the pruned SOMA/OCRA ontology (MO_pruned.owl) to enrich
            retrieval with reasoned ontological facts. Keys: ``enabled``,
            ``base_url``, ``repository``, ``timeout``.
        logger : Optional[logging.Logger]
            ROS2 node logger reference.
        embeddings : Optional[Any]
            A ready-made LangChain embeddings object. If ``None`` the HuggingFace
            model ``embedding_model_name`` is loaded (injectable for tests).
        hypothesis_graphs_path : Optional[str]
            Directory where per-hypothesis graphs are persisted as JSON. Defaults
            to ``<chroma_path>_hypothesis_graphs``.
        sources : Optional[List[Any]]
            ``SourceConfig`` objects or dicts. Default: the classic ROS pair
            (``logs`` + ``hypotheses``, see :func:`default_sources`).
        hypothesis_states : Optional[Dict[str, Any]]
            State vocabulary for hypotheses (default: :data:`DEFAULT_HYPOTHESIS_STATES`).
        ontology : Any
            ``None`` = the built-in robot ontology; ``"none"`` = no static ontology;
            a dict (``components``, ``nodes``, ``dependencies``, optional ``root``) or
            an object exposing the ``RobotOntology`` static getters.
        system_description : str
            What the explaining LLM is told it is explaining (used in the ``explain``
            prompt), e.g. ``"a service robot that interacts with elderly people"``.
        audiences : Optional[Dict[str, Any]]
            Overrides of the ``user`` / ``expert`` profiles (or new ones):
            ``{name: {instruction, max_words, show_probability}}``.
        """
        self.logger = logger or logging.getLogger(__name__)
        self.refinement_model = refinement_model_name
        self.system_description = system_description
        # Verbalisation of a case (see explanation.py): audiences, the loaded case and
        # the open conversations.
        self.audiences = expl.audience_profiles(audiences)
        self.case: Optional[expl.Case] = None
        self.sessions: Dict[str, expl.ExplanationSession] = {}
        self._case_sources: Tuple[Optional[str], Optional[str]] = (None, None)
        self._window_s = 2.0
        self.hypothesis_states = normalize_hypothesis_states(hypothesis_states)

        # Static ontology seeding the structural graph.
        if ontology is None:
            self.ontology: Any = RobotOntology
        elif ontology == "none":
            self.ontology = _DictOntology({})
        elif isinstance(ontology, dict):
            self.ontology = _DictOntology(ontology)
        else:
            self.ontology = ontology
        self.graph_root = getattr(self.ontology, "root", DEFAULT_GRAPH_ROOT)

        # Initialize embeddings (HuggingFace unless one is injected)
        self.embeddings = embeddings or HuggingFaceEmbeddings(model_name=embedding_model_name)

        # Sources: one persistent Chroma collection (+ BM25) each.
        cfgs = [s if isinstance(s, SourceConfig) else SourceConfig.from_dict(s)
                for s in (sources if sources is not None else default_sources())]
        names = [c.name for c in cfgs]
        if not cfgs or len(set(names)) != len(names):
            raise ValueError(f"sources must be a non-empty list with unique names, got {names}")
        colls = [c.collection for c in cfgs]
        if len(set(colls)) != len(colls):
            raise ValueError(f"sources must use different Chroma collections, got {colls}")
        self.sources: Dict[str, SourceConfig] = {c.name: c for c in cfgs}
        self.indexes: Dict[str, _HybridIndex] = {}
        for cfg in cfgs:
            store = Chroma(
                collection_name=cfg.collection,
                persist_directory=chroma_path,
                embedding_function=self.embeddings,
            )
            self.indexes[cfg.name] = _HybridIndex(store, self.logger)
        # First evidence source: target of ``store_document`` / legacy accessors.
        self._primary: Optional[str] = next(
            (c.name for c in cfgs if c.role == ROLE_EVIDENCE), None)
        self.vector_db = self.indexes[self._primary].store if self._primary else None

        # Initialize the Dynamic Knowledge Graph and bootstrap base ontology
        self.graph_rag = nx.DiGraph()
        self._bootstrap_with_ontology()

        # Hypotheses: registry of full texts and one graph per hypothesis. The
        # per-hypothesis graphs are overlays kept apart from ``graph_rag`` so a
        # conjectured edge can never contaminate the dependency traversals.
        self.hypotheses: Dict[str, Dict[str, Any]] = {}
        self.hypothesis_graphs: Dict[str, nx.DiGraph] = {}
        self._hyp_graph_dir = hypothesis_graphs_path or (
            os.path.normpath(chroma_path) + "_hypothesis_graphs")

        # Optional ontological reasoning layer over the pruned SOMA/OCRA ontology.
        self.graphdb: Optional["GraphDBClient"] = None
        self._init_graphdb(graphdb_config or {})

        # Rebuild the in-memory BM25 indices and hypothesis state from disk so the
        # hybrid retrieval works right after a restart.
        restored = {n: ix.load_existing() for n, ix in self.indexes.items()}
        self._restore_hypotheses()
        if any(restored.values()):
            self._log_info("Restored from persistent storage: " + ", ".join(
                f"{n}={c} chunks" for n, c in restored.items()) +
                f" ({len(self.hypotheses)} hypotheses).")

    # Legacy accessors: the logs index used to be stored directly on the server.
    @property
    def ensemble_retriever(self) -> Optional[EnsembleRetriever]:
        return self.indexes[self._primary].ensemble if self._primary else None

    @property
    def bm25_retriever(self) -> Optional[BM25Retriever]:
        return self.indexes[self._primary].bm25 if self._primary else None

    @property
    def _all_documents(self) -> List[Document]:
        return self.indexes[self._primary].documents if self._primary else []

    def _init_graphdb(self, cfg: Dict[str, Any]) -> None:
        """Connect to GraphDB if enabled; degrade gracefully otherwise."""
        if not cfg.get("enabled", False):
            return
        if GraphDBClient is None:
            self._log_warning("graphdb_client no disponible; capa ontológica desactivada.")
            return
        client = GraphDBClient(
            base_url=cfg.get("base_url", "http://localhost:7200"),
            repository=cfg.get("repository", "mo"),
            timeout=int(cfg.get("timeout", 30)),
            logger=self.logger,
        )
        if client.is_available():
            self.graphdb = client
            self._log_info(
                f"Capa ontológica GraphDB activa (repo '{client.repository}')."
            )
        else:
            self._log_warning(
                "GraphDB configurado pero no responde; se usa solo el grafo NetworkX."
            )

    def _bootstrap_with_ontology(self) -> None:
        """Seed the GraphRAG memory with factory constraints from the ontology."""
        self._log_info("Bootstrapping GraphRAG with the static ontology rules...")

        # 1. Inject abstract components
        for component in self.ontology.get_static_components():
            self.graph_rag.add_node(component, type="Component")
            self.graph_rag.add_edge(self.graph_root, component, relation="HAS_COMPONENT")

        # 2. Inject native ROS2 software nodes
        for node, component in self.ontology.get_static_nodes().items():
            self.graph_rag.add_node(node, type="Node")
            self.graph_rag.add_edge(component, node, relation="RUNS_NODE")

        # 3. Inject strict causal dependencies
        for node_a, node_b in self.ontology.get_static_dependencies():
            self.graph_rag.add_edge(node_a, node_b, relation="DEPENDS_ON")

    def _log_info(self, msg: str) -> None:
        if self.logger:
            self.logger.info(msg)

    def _log_warning(self, msg: str) -> None:
        if self.logger:
            self.logger.warning(msg)

    # ------------------------------------------------------------------ #
    # Evidence / reference records
    # ------------------------------------------------------------------ #
    def store_document(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """Index a record into the primary evidence source (ROS logs by default).

        Parameters
        ----------
        text : str
            The raw log message.
        metadata : Optional[Dict[str, Any]]
            Additional execution payload (node_name, function, log_level).

        Returns
        -------
        bool
            True if stored successfully.
        """
        if self._primary is None:
            self._log_warning("No evidence source configured; cannot store the document.")
            return False
        return self.store_record(self._primary, text, metadata)

    def store_record(self, source: str, text: str,
                     metadata: Optional[Dict[str, Any]] = None,
                     record_id: Optional[str] = None) -> bool:
        """Index one record into an ``evidence`` or ``reference`` source.

        With the ``ros_nodes`` graph adapter the record also becomes
        ``Node -> Function -> Log`` in the knowledge graph. ``record_id`` makes the
        operation idempotent (the previous record with that id is replaced).
        """
        cfg = self.sources.get(source)
        if cfg is None or cfg.role == ROLE_HYPOTHESIS:
            self._log_warning(f"'{source}' is not an evidence/reference source.")
            return False
        if not text or not text.strip():
            self._log_warning("Attempted to store an empty document.")
            return False

        meta = dict(metadata or {})
        fmt: Dict[str, Any] = {k: str(v) for k, v in meta.items()}
        fmt["text"] = text

        if cfg.graph == GRAPH_ROS:
            fmt = {**ROS_DEFAULTS, **fmt}
            node_name = fmt["node_name"]
            node_function = fmt["node_function"]
            log_level = fmt["log_level"]

            # Generate topological unique node IDs
            func_id = f"{node_name}::{node_function}"
            log_id = f"Log_{node_name}_{self.graph_rag.number_of_nodes()}"

            # 1. Handle runtime discovery of undocumented ROS2 nodes
            if not self.graph_rag.has_node(node_name):
                self.graph_rag.add_node(node_name, type="Node")
                self.graph_rag.add_edge(self.graph_root, node_name, relation="RUNS_DYNAMIC_NODE")

            # 2. Link execution function scope
            if not self.graph_rag.has_node(func_id):
                self.graph_rag.add_node(func_id, type="Function", name=node_function)
                self.graph_rag.add_edge(node_name, func_id, relation="EXECUTES")

            # 3. Append the event instance node
            self.graph_rag.add_node(log_id, type="Log", content=text, level=log_level)
            self.graph_rag.add_edge(func_id, log_id, relation="GENERATED")

            # Map vector instance back to its graph coordinate
            meta['graph_node_id'] = log_id

        # Context-enriched text for the vector embeddings
        try:
            enriched = cfg.text_template.format_map(_SafeDict(fmt))
        except (ValueError, IndexError, KeyError, AttributeError) as e:
            self._log_warning(f"Bad text_template for source '{source}' ({e}); using plain text.")
            enriched = text

        index = self.indexes[source]
        ids: Optional[List[str]] = None
        if record_id:
            meta['record_id'] = record_id
            index.remove_where('record_id', record_id)
        chunks = self._split_document(Document(page_content=enriched,
                                               metadata=_clean_metadata(meta)))
        if record_id:
            ids = [f"{record_id}::{i}" for i in range(len(chunks))]
        index.add(chunks, ids=ids)
        return True

    # ------------------------------------------------------------------ #
    # Loading records from files
    # ------------------------------------------------------------------ #
    @staticmethod
    def record_from_item(item: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        """``text`` (or every field as ``key: value`` lines) plus the other fields as metadata."""
        meta = {k: v for k, v in item.items() if k != "text" and isinstance(v, (str, int, float, bool))}
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            text = "\n".join(f"{k}: {v}" for k, v in item.items() if v not in (None, ""))
        return text, meta

    def load_directory(self, source: str, directory: str) -> int:
        """Load every ``*.json`` / ``*.csv`` / ``*.txt`` / ``*.md`` file of a folder.

        * ``evidence`` / ``reference`` sources: a JSON object/list or a CSV row is
          one record (``text`` key, or all fields; the rest become metadata); a text
          file is one record. Records get a deterministic id, so reloading is
          idempotent.
        * ``hypothesis`` sources: see :meth:`load_hypotheses_from_directory`.

        Returns
        -------
        int
            Number of records stored.
        """
        cfg = self.sources.get(source)
        if cfg is None:
            self._log_warning(f"Unknown source '{source}'.")
            return 0
        if cfg.role == ROLE_HYPOTHESIS:
            return self.load_hypotheses_from_directory(directory, source=source)
        if not directory or not os.path.isdir(directory):
            self._log_warning(f"Directory '{directory}' of source '{source}' does not exist.")
            return 0
        count = 0
        for fname in sorted(os.listdir(directory)):
            path = os.path.join(directory, fname)
            stem, ext = os.path.splitext(fname)
            ext = ext.lower()
            try:
                items: List[Dict[str, Any]] = []
                if ext == ".json":
                    with open(path, encoding="utf-8") as fh:
                        payload = json.load(fh)
                    items = payload if isinstance(payload, list) else [payload]
                elif ext == ".csv":
                    with open(path, encoding="utf-8", newline="") as fh:
                        items = list(csv.DictReader(fh))
                elif ext in (".txt", ".md"):
                    with open(path, encoding="utf-8") as fh:
                        items = [{"text": fh.read(), "file": fname}]
                for item in items:
                    text, meta = self.record_from_item(item)
                    rid = hashlib.sha1(
                        (source + json.dumps(item, sort_keys=True, default=str)).encode("utf-8")
                    ).hexdigest()[:16]
                    count += 1 if self.store_record(source, text, meta, record_id=rid) else 0
            except Exception as e:
                self._log_warning(f"Could not load '{fname}' into source '{source}': {e}")
        self._log_info(f"Loaded {count} records into source '{source}' from '{directory}'.")
        return count

    # ------------------------------------------------------------------ #
    # Hypotheses / simulations (verified upstream, with a state; one graph each)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _new_hypothesis_id(text: str) -> str:
        """Deterministic id from the text, so re-loading the same file is idempotent."""
        return "H_" + hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:8]

    def _hypothesis_sources(self) -> List[str]:
        return [n for n, c in self.sources.items() if c.role == ROLE_HYPOTHESIS]

    def _state_info(self, state: Optional[str]) -> Dict[str, str]:
        """``{"trust", "label"}`` of a state; unknown / missing => undecided."""
        if state in self.hypothesis_states:
            return self.hypothesis_states[state]
        return {"trust": "open", "label": "state not specified"}

    def store_hypothesis(
        self,
        text: str,
        hypothesis_id: Optional[str] = None,
        source_type: str = "hypothesis",
        about_nodes: Optional[List[str]] = None,
        graph: Optional[Dict[str, Any]] = None,
        state: Optional[str] = None,
        check: Optional[str] = None,
        probability: Optional[float] = None,
        source: Optional[str] = None,
    ) -> Optional[str]:
        """Index a hypothesis / simulation result that was verified upstream.

        Storing an existing ``hypothesis_id`` replaces it (text, state, graph, links).
        Hypothesis ids are global across sources.

        Parameters
        ----------
        text : str
            Free-text hypothesis or simulation summary.
        hypothesis_id : Optional[str]
            Stable id; derived from the text when omitted.
        source_type : str
            ``"hypothesis"`` or ``"simulation"`` (anything else becomes ``hypothesis``).
        about_nodes : Optional[List[str]]
            Graph nodes / components it talks about; linked to it with
            ``HYPOTHESIZES_ABOUT`` edges (those that exist in the graph).
        graph : Optional[Dict[str, Any]]
            Optional graph of the hypothesis: ``{"edges": [{"source", "target",
            "relation"}, ...]}`` (``relation`` defaults to ``DEPENDS_ON``).
        state : Optional[str]
            Verification state, one of the configured vocabulary
            (default: accepted, accepted_by_simulation, discarded_by_simulation,
            discarded_by_evidence). Unknown states are rejected; ``None`` is stored
            as unspecified.
        check : Optional[str]
            The check/evidence/simulation that decided the state.
        probability : Optional[float]
            Probability in [0, 1] if the upstream system provides one.
        source : Optional[str]
            Which hypothesis source receives it (default: the first one).

        Returns
        -------
        Optional[str]
            The hypothesis id, or ``None`` if the input was rejected.
        """
        if not text or not text.strip():
            self._log_warning("Attempted to store an empty hypothesis.")
            return None
        src = source or (self._hypothesis_sources() or [None])[0]
        if src is None or self.sources.get(src) is None or self.sources[src].role != ROLE_HYPOTHESIS:
            self._log_warning(f"No hypothesis source available (asked for {source!r}).")
            return None
        hyp_id = (hypothesis_id or "").strip() or self._new_hypothesis_id(text)
        if source_type not in HYPOTHESIS_SOURCE_TYPES:
            source_type = "hypothesis"
        nodes = list(dict.fromkeys(n.strip() for n in (about_nodes or []) if n and n.strip()))

        if state in (None, ""):
            state = None
            self._log_warning(f"Hypothesis '{hyp_id}' has no state; stored as unspecified.")
        elif state not in self.hypothesis_states:
            self._log_warning(f"Hypothesis '{hyp_id}' rejected: unknown state '{state}'. "
                              f"Valid states: {list(self.hypothesis_states)}.")
            return None
        if probability is not None:
            try:
                probability = float(probability)
            except (TypeError, ValueError):
                probability = -1.0
            if not 0.0 <= probability <= 1.0:
                self._log_warning(f"Hypothesis '{hyp_id}' rejected: probability must be in [0, 1].")
                return None
        check = (check or "").strip() or None

        # Validate the optional graph before touching any state.
        hyp_graph = None
        if graph:
            try:
                hyp_graph = self._build_graph_from_spec(graph)
            except ValueError as e:
                self._log_warning(f"Hypothesis '{hyp_id}' rejected: invalid graph ({e}).")
                return None

        previous = self.hypotheses.get(hyp_id)       # replace semantics (any source)
        if previous and previous.get("source") in self.indexes:
            self.indexes[previous["source"]].remove_where("hypothesis_id", hyp_id)
        index = self.indexes[src]
        index.remove_where("hypothesis_id", hyp_id)

        label = self._state_info(state)["label"]
        enriched = (f"{source_type.capitalize()} {hyp_id} [state: {label}]"
                    + (f" about nodes: {', '.join(nodes)}" if nodes else "")
                    + f". {text.strip()}"
                    + (f" Deciding check: {check}." if check else ""))
        base_meta: Dict[str, Any] = {
            "source": source_type,
            "source_type": source_type,
            "source_name": src,
            "hypothesis_id": hyp_id,
            "about_nodes": ",".join(nodes),
            "graph_node_id": f"Hypothesis::{hyp_id}",
            "has_graph": hyp_graph is not None,
            "state": state or UNSPECIFIED_STATE,
            "check": check,
            "probability": probability,
        }
        chunks = self._split_document(
            Document(page_content=enriched, metadata=_clean_metadata(base_meta)))
        for i, chunk in enumerate(chunks):
            chunk.metadata = dict(chunk.metadata)
            if i == 0:   # full text kept once so it can be restored after a restart
                chunk.metadata["full_text"] = text.strip()
        index.add(chunks, ids=[f"{hyp_id}::{i}" for i in range(len(chunks))])

        self.hypotheses[hyp_id] = {
            "text": text.strip(), "source_type": source_type, "about_nodes": nodes,
            "state": state or UNSPECIFIED_STATE, "check": check,
            "probability": probability, "source": src}
        self._register_hypothesis_in_graph(hyp_id, source_type, nodes, state)
        if hyp_graph is not None:
            self.hypothesis_graphs[hyp_id] = hyp_graph
            self._persist_hypothesis_graph(hyp_id, graph)
        else:
            self.hypothesis_graphs.pop(hyp_id, None)
            self._delete_persisted_hypothesis_graph(hyp_id)
        return hyp_id

    def load_hypotheses_from_directory(self, directory: str, source: Optional[str] = None) -> int:
        """Load hypotheses/simulations from ``*.json`` and ``*.txt``/``*.md`` files.

        A JSON file holds one object (or a list of objects) with keys ``text``
        (required), ``id``, ``type`` (``hypothesis``/``simulation``), ``state``,
        ``check``, ``probability``, ``about_nodes`` and ``graph``. Plain text files
        become a hypothesis whose id is the file stem (state unspecified). Re-loading
        is idempotent.

        Returns
        -------
        int
            Number of hypotheses stored.
        """
        if not directory or not os.path.isdir(directory):
            self._log_warning(f"hypotheses_directory '{directory}' does not exist.")
            return 0
        count = 0
        for fname in sorted(os.listdir(directory)):
            path = os.path.join(directory, fname)
            stem, ext = os.path.splitext(fname)
            try:
                if ext.lower() == ".json":
                    with open(path, encoding="utf-8") as fh:
                        payload = json.load(fh)
                    items = payload if isinstance(payload, list) else [payload]
                    for it in items:
                        hid = self.store_hypothesis(
                            it.get("text", ""), hypothesis_id=it.get("id") or None,
                            source_type=it.get("type", "hypothesis"),
                            about_nodes=it.get("about_nodes"), graph=it.get("graph"),
                            state=it.get("state"), check=it.get("check"),
                            probability=it.get("probability"), source=source)
                        count += 1 if hid else 0
                elif ext.lower() in (".txt", ".md"):
                    with open(path, encoding="utf-8") as fh:
                        hid = self.store_hypothesis(fh.read(), hypothesis_id=stem, source=source)
                    count += 1 if hid else 0
            except Exception as e:
                self._log_warning(f"Could not load hypothesis file '{fname}': {e}")
        self._log_info(f"Loaded {count} hypotheses from '{directory}'.")
        return count

    def _register_hypothesis_in_graph(self, hyp_id: str, source_type: str,
                                      about_nodes: List[str],
                                      state: Optional[str] = None) -> None:
        """Add the hypothesis node and its HYPOTHESIZES_ABOUT links to the main graph."""
        gid = f"Hypothesis::{hyp_id}"
        if self.graph_rag.has_node(gid):
            self.graph_rag.remove_node(gid)
        self.graph_rag.add_node(gid, type="Hypothesis", source_type=source_type,
                                state=state or UNSPECIFIED_STATE)
        for n in about_nodes:
            if self.graph_rag.has_node(n):
                self.graph_rag.add_edge(gid, n, relation="HYPOTHESIZES_ABOUT")
            else:
                self._log_warning(f"Hypothesis '{hyp_id}' mentions unknown node '{n}'.")

    @staticmethod
    def _build_graph_from_spec(spec: Dict[str, Any]) -> nx.DiGraph:
        """Build a DiGraph from ``{"edges": [...]}`` (dicts or ``[src, dst, rel]``)."""
        edges = spec.get("edges") if isinstance(spec, dict) else None
        if not edges:
            raise ValueError("'edges' is missing or empty")
        g = nx.DiGraph()
        for e in edges:
            if isinstance(e, dict):
                src, dst, rel = e.get("source"), e.get("target"), e.get("relation", "DEPENDS_ON")
            elif isinstance(e, (list, tuple)) and len(e) in (2, 3):
                src, dst = e[0], e[1]
                rel = e[2] if len(e) == 3 else "DEPENDS_ON"
            else:
                raise ValueError(f"malformed edge: {e!r}")
            if not (isinstance(src, str) and isinstance(dst, str) and src.strip() and dst.strip()):
                raise ValueError(f"edge needs non-empty 'source' and 'target': {e!r}")
            g.add_edge(src.strip(), dst.strip(), relation=str(rel))
        return g

    def _graph_file(self, hyp_id: str) -> str:
        safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in hyp_id)
        return os.path.join(self._hyp_graph_dir, f"{safe}.json")

    def _persist_hypothesis_graph(self, hyp_id: str, spec: Dict[str, Any]) -> None:
        try:
            os.makedirs(self._hyp_graph_dir, exist_ok=True)
            g = self.hypothesis_graphs[hyp_id]
            payload = {"hypothesis_id": hyp_id, "edges": [
                {"source": u, "target": v, "relation": d.get("relation", "DEPENDS_ON")}
                for u, v, d in g.edges(data=True)]}
            with open(self._graph_file(hyp_id), "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
        except OSError as e:
            self._log_warning(f"Could not persist graph of hypothesis '{hyp_id}': {e}")

    def _delete_persisted_hypothesis_graph(self, hyp_id: str) -> None:
        try:
            os.remove(self._graph_file(hyp_id))
        except FileNotFoundError:
            pass
        except OSError as e:
            self._log_warning(f"Could not delete graph of hypothesis '{hyp_id}': {e}")

    def _restore_hypotheses(self) -> None:
        """Rebuild the hypothesis registry, graph links and graphs after a restart."""
        for src in self._hypothesis_sources():
            for doc in self.indexes[src].documents:
                meta = doc.metadata
                hyp_id = meta.get("hypothesis_id")
                if hyp_id and "full_text" in meta:   # first chunk carries the full text
                    nodes = [n for n in str(meta.get("about_nodes", "")).split(",") if n]
                    stype = meta.get("source_type", "hypothesis")
                    state = meta.get("state", UNSPECIFIED_STATE)
                    self.hypotheses[hyp_id] = {
                        "text": meta["full_text"], "source_type": stype, "about_nodes": nodes,
                        "state": state, "check": meta.get("check"),
                        "probability": meta.get("probability"), "source": src}
                    self._register_hypothesis_in_graph(hyp_id, stype, nodes, state)
        if os.path.isdir(self._hyp_graph_dir):
            for fname in os.listdir(self._hyp_graph_dir):
                if not fname.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(self._hyp_graph_dir, fname), encoding="utf-8") as fh:
                        payload = json.load(fh)
                    hyp_id = payload["hypothesis_id"]
                    if hyp_id in self.hypotheses:
                        self.hypothesis_graphs[hyp_id] = self._build_graph_from_spec(payload)
                except (OSError, ValueError, KeyError) as e:
                    self._log_warning(f"Skipping hypothesis graph '{fname}': {e}")

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_where(where: Optional[Dict[str, Any]]) -> Optional[Dict[str, List[Any]]]:
        if not where:
            return None
        out = {k: (list(v) if isinstance(v, (list, tuple, set)) else [v])
               for k, v in where.items()}
        out = {k: v for k, v in out.items() if v}
        return out or None

    def retrieve_documents(self, query: str, k: int = 4, collection: str = LOGS,
                           where: Optional[Dict[str, Any]] = None) -> str:
        """Perform standard vector/keyword retrieval returning a JSON string.

        Parameters
        ----------
        query : str
            The diagnostic search phrase.
        k : int
            Number of top relevant items to slice.
        collection : str
            Name of the source to search (default ``"logs"``).
        where : Optional[Dict[str, Any]]
            Metadata filter ``{key: value | [values]}``; e.g. ``{"state": ["accepted"]}``
            on a hypothesis source.

        Returns
        -------
        str
            JSON encoded string containing standard retrieval responses.
        """
        cfg = self.sources.get(collection)
        if cfg is None:
            return json.dumps({"status": "error",
                               "message": f"Unknown collection '{collection}'.", "results": []})
        index = self.indexes[collection]
        if not index.ensemble:
            return json.dumps({"status": "error",
                               "message": f"No {collection} indexed yet.", "results": []})

        docs = index.invoke(query, self._normalize_where(where))
        results = []
        for doc in docs[:k]:
            meta = doc.metadata
            if cfg.role == ROLE_HYPOTHESIS:
                results.append({
                    "content": doc.page_content,
                    "node_name": meta.get("about_nodes", ""),
                    "node_function": meta.get("hypothesis_id", ""),
                    "log_level": "INFO",
                    "graph_node_id": meta.get("graph_node_id", ""),
                    "source": meta.get("source_type", "hypothesis"),
                    "hypothesis_id": meta.get("hypothesis_id", ""),
                    "state": meta.get("state", UNSPECIFIED_STATE),
                })
            elif cfg.graph == GRAPH_ROS:
                results.append({
                    "content": doc.page_content,
                    "node_name": meta.get("node_name", "Unknown"),
                    "node_function": meta.get("node_function", "Unknown"),
                    "log_level": meta.get("log_level", "INFO"),
                    "graph_node_id": meta.get("graph_node_id", "")
                })
            else:
                results.append({
                    "content": doc.page_content,
                    "node_name": str(meta.get("node_name", "")),
                    "node_function": str(meta.get("node_function", "")),
                    "log_level": str(meta.get("log_level", "INFO")),
                    "graph_node_id": meta.get("graph_node_id", ""),
                    "source": cfg.name,
                    "metadata": dict(meta),
                })

        return json.dumps({
            "status": "success",
            "total_results": len(results),
            "results": results
        }, indent=2)

    def retrieve_documents_multi(self, query: str, k: int = 4,
                                 collections: Optional[List[str]] = None,
                                 filters: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        """Flat retrieval over several sources; each result carries ``collection``.

        Parameters
        ----------
        collections : Optional[List[str]]
            Sources to search; ``None`` = all of them.
        filters : Optional[Dict[str, Dict[str, Any]]]
            Per-source metadata filters, ``{source: {key: value | [values]}}``.

        Status is ``success`` if at least one requested source answered.
        """
        names = [c for c in (collections or list(self.sources)) if c in self.sources]
        names = names or list(self.sources)
        results: List[Dict[str, Any]] = []
        last_error: Optional[Dict[str, Any]] = None
        for name in names:
            part = json.loads(self.retrieve_documents(
                query, k=k, collection=name, where=(filters or {}).get(name)))
            if part.get("status") == "success":
                for r in part["results"]:
                    r["collection"] = name
                results.extend(part["results"])
            else:
                last_error = part
        if not results and last_error is not None:
            return json.dumps(last_error)
        return json.dumps({"status": "success", "total_results": len(results),
                           "results": results}, indent=2)

    def _dependency_descendants(self, node_name: str, closure: bool = False) -> List[str]:
        """Return DEPENDS_ON descendants of a node: one-hop $\\Delta(n)$ or the
        transitive closure $\\Delta^{*}(n)$ (``closure=True``)."""
        if not self.graph_rag.has_node(node_name):
            return []
        if not closure:
            return [s for s in self.graph_rag.successors(node_name)
                    if (self.graph_rag.get_edge_data(node_name, s) or {}).get(
                        'relation') == 'DEPENDS_ON']
        # Transitive closure over the DEPENDS_ON subgraph via nx.descendants.
        dep_edges = [(u, v) for u, v, d in self.graph_rag.edges(data=True)
                     if d.get('relation') == 'DEPENDS_ON']
        dep_graph = nx.DiGraph(dep_edges)
        if node_name not in dep_graph:
            return []
        return sorted(nx.descendants(dep_graph, node_name))

    def _dependency_ancestors(self, node_name: str,
                              max_depth: Optional[int] = None) -> List[Tuple[str, int]]:
        """Return the DEPENDS_ON ancestors of a node, i.e. the nodes that invoke
        or require it (upstream "trigger chain"), as ``(ancestor, hops)`` pairs
        sorted nearest first.

        Parameters
        ----------
        node_name : str
            Node whose callers/orchestrators are wanted.
        max_depth : Optional[int]
            Maximum number of hops to climb. ``None`` or ``<= 0`` climbs the whole
            chain (transitive closure, up to the top-level orchestrator).
        """
        if not self.graph_rag.has_node(node_name):
            return []
        limit = max_depth if (max_depth is not None and max_depth > 0) else None
        # Breadth-first search over incoming DEPENDS_ON edges. ``seen`` guards
        # against cycles, so the walk always terminates.
        seen = {node_name}
        frontier = [node_name]
        found: List[Tuple[str, int]] = []
        depth = 0
        while frontier and (limit is None or depth < limit):
            depth += 1
            nxt: List[str] = []
            for n in frontier:
                for pred in self.graph_rag.predecessors(n):
                    rel = (self.graph_rag.get_edge_data(pred, n) or {}).get('relation')
                    if rel == 'DEPENDS_ON' and pred not in seen:
                        seen.add(pred)
                        nxt.append(pred)
                        found.append((pred, depth))
            frontier = nxt
        return found

    def retrieve_with_graph_context(self, query: str, k: int = 4,
                                    closure: bool = False,
                                    include_ancestors: bool = False,
                                    ancestor_depth: Optional[int] = None,
                                    collections: Optional[List[str]] = None,
                                    use_hypothesis_graphs: bool = False,
                                    filters: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        """Build the LLM context from one or several sources.

        Parameters
        ----------
        query : str
            The diagnostic query.
        k : int
            Top vector elements to fetch (per source).
        closure : bool
            If ``False`` (default) use the one-hop dependency set $\\Delta(n)$;
            if ``True`` use the transitive closure $\\Delta^{*}(n)$
            (GraphRAG-$*$ configuration).
        include_ancestors : bool
            If ``True``, also add the *upstream* trigger chain of each retrieved
            node (which nodes invoke/orchestrate it). Off by default so the
            published GraphRAG / GraphRAG-$*$ configurations are unchanged.
        ancestor_depth : Optional[int]
            Hops to climb when ``include_ancestors`` is set. ``None`` or ``<= 0``
            (default) climbs the full chain up to the top-level orchestrator.
        collections : Optional[List[str]]
            Sources to use. ``None`` (default) keeps the original behaviour: the
            primary evidence source only, no section headers. With several sources
            each one gets a labelled section. Sources with nothing indexed are
            skipped, and a single evidence source is rendered without header.
        use_hypothesis_graphs : bool
            List the graph of each retrieved hypothesis (edges new to the base
            graph are marked).
        filters : Optional[Dict[str, Dict[str, Any]]]
            Per-source metadata filters, e.g. ``{"hypotheses": {"state": ["accepted"]}}``.

        Returns
        -------
        str
            A structured story string combining retrieved records with topological
            constraints.
        """
        filters = filters or {}
        kw = dict(closure=closure, include_ancestors=include_ancestors,
                  ancestor_depth=ancestor_depth, use_hyp_graphs=use_hypothesis_graphs)
        if collections is None:
            if self._primary is None:
                return ""
            return self._source_context(self._primary, query, k, where=filters.get(self._primary), **kw)

        unknown = [c for c in collections if c not in self.sources]
        if unknown:
            self._log_warning(f"Ignoring unknown sources {unknown}.")
        names = [c for c in collections if c in self.sources and self.indexes[c].documents]
        if not names:
            return ""
        if len(names) == 1 and self.sources[names[0]].role == ROLE_EVIDENCE:
            return self._source_context(names[0], query, k, where=filters.get(names[0]), **kw)

        sections = []
        for n in names:
            ctx = self._source_context(n, query, k, where=filters.get(n), **kw)
            sections.append(f"=== {self.sources[n].title} ===\n{ctx or '(none retrieved)'}")
        return "\n\n".join(sections)

    def _source_context(self, name: str, query: str, k: int, *, closure: bool,
                        include_ancestors: bool, ancestor_depth: Optional[int],
                        use_hyp_graphs: bool, where: Optional[Dict[str, Any]]) -> str:
        """Dispatch on the source role / graph adapter."""
        cfg = self.sources[name]
        if cfg.role == ROLE_HYPOTHESIS:
            return self._hypotheses_context(name, query, k, use_hyp_graphs, where)
        if cfg.graph == GRAPH_ROS:
            return self._ros_context(name, query, k, closure, include_ancestors,
                                     ancestor_depth, where)
        return self._plain_context(name, query, k, where)

    def _plain_context(self, name: str, query: str, k: int, where: Optional[Dict[str, Any]]) -> str:
        """Records of a source without graph: the text plus its descriptive metadata."""
        raw = json.loads(self.retrieve_documents(query, k=k, collection=name, where=where))
        hidden = {"record_id", "graph_node_id", "case_id", "window"}
        stories = []
        for r in raw.get("results", []):
            story = f"- {r['content']}\n"
            fields = "; ".join(f"{key}={val}" for key, val in r.get("metadata", {}).items()
                               if key not in hidden)
            if fields:
                story += f"  [Record metadata]: {fields}\n"
            stories.append(story)
        return "\n".join(stories)

    def _ros_context(self, name: str, query: str, k: int, closure: bool,
                     include_ancestors: bool, ancestor_depth: Optional[int],
                     where: Optional[Dict[str, Any]] = None) -> str:
        """Observed-evidence stories: retrieved logs + ontology dependency context."""
        raw_results_json = self.retrieve_documents(query, k=k, collection=name, where=where)
        raw_results = json.loads(raw_results_json)

        context_stories = []

        for doc in raw_results.get('results', []):
            node_name = doc['node_name']
            content = doc['content']

            # Walk structural dependencies on NetworkX from the ontology
            dependencies = self._dependency_descendants(node_name, closure=closure)

            story = f"- Event Log: '{content}' (Node context: '{node_name}').\n"
            if dependencies:
                story += f"  [Ontology Constraint]: Note that node '{node_name}' strictly depends on: {', '.join(dependencies)}.\n"
            elif include_ancestors:
                # Wording that does not contradict the upstream trigger chain below.
                story += f"  [Ontology Constraint]: Node '{node_name}' has no downstream dependencies.\n"
            else:
                story += f"  [Ontology Constraint]: Node '{node_name}' operates independently in its component domain.\n"

            if include_ancestors and self.graph_rag.has_node(node_name):
                ancestors = self._dependency_ancestors(node_name, ancestor_depth)
                if ancestors:
                    chain = ', '.join(
                        f"{a} ({h} hop{'s' if h > 1 else ''})" for a, h in ancestors)
                    story += (f"  [Ontology Trigger Chain]: node '{node_name}' is invoked/required by "
                              f"(nearest first): {chain}.\n")
                else:
                    story += (f"  [Ontology Trigger Chain]: node '{node_name}' is not required by any "
                              f"other node (top-level).\n")

            context_stories.append(story)

        return "\n".join(context_stories)

    def _hypotheses_context(self, name: str, query: str, k: int, use_graphs: bool,
                            where: Optional[Dict[str, Any]] = None) -> str:
        """One story per retrieved hypothesis: full text, state, deciding check, graph."""
        raw = json.loads(self.retrieve_documents(query, k=k, collection=name, where=where))
        seen: List[str] = []
        for r in raw.get("results", []):
            hid = r.get("hypothesis_id")
            if hid and hid not in seen and hid in self.hypotheses:
                seen.append(hid)

        # Display order: the state vocabulary order (accepted first), then the rest.
        order = list(self.hypothesis_states)
        seen.sort(key=lambda h: (order.index(self.hypotheses[h]["state"])
                                 if self.hypotheses[h]["state"] in order else len(order)))

        stories = []
        for hid in seen:
            info = self.hypotheses[hid]
            label = self._state_info(info["state"])["label"]
            about = ", ".join(info["about_nodes"]) or "unspecified"
            head = f"{info['source_type'].capitalize()} {hid} | state: {label} | about: {about}"
            if info.get("probability") is not None:
                head += f" | p={info['probability']:g}"
            story = f"- [{head}] {info['text']}\n"
            if info.get("check"):
                story += f"  [Deciding check]: {info['check']}\n"
            hg = self.hypothesis_graphs.get(hid) if use_graphs else None
            if hg is not None:
                edges = []
                for u, v, d in list(hg.edges(data=True))[:_MAX_GRAPH_EDGES_IN_CONTEXT]:
                    rel = d.get("relation", "DEPENDS_ON")
                    known = (self.graph_rag.has_edge(u, v)
                             and self.graph_rag.get_edge_data(u, v).get("relation") == rel)
                    edges.append(f"{u} -[{rel}]-> {v} ("
                                 f"{'already in ontology' if known else 'not in ontology'})")
                story += (f"  [Hypothesized graph {hid} (state: {label})]: "
                          + "; ".join(edges) + ".\n")
            stories.append(story)
        return "\n".join(stories)

    def _ontology_terms_in_query(self, query: str, max_terms: int = 5) -> List[str]:
        """Map query words to prioritised ontology class IRIs (via GraphDB).

        Thin wrapper over :meth:`GraphDBClient.terms_in_query` so the same ranking
        logic is shared by the online node and the offline evaluation harness.
        """
        if not self.graphdb:
            return []
        return self.graphdb.terms_in_query(query, max_terms=max_terms)

    def retrieve_with_reasoned_facts(self, query: str, k: int = 4,
                                     closure: bool = False,
                                     include_ancestors: bool = False,
                                     ancestor_depth: Optional[int] = None,
                                     collections: Optional[List[str]] = None,
                                     use_hypothesis_graphs: bool = False,
                                     filters: Optional[Dict[str, Dict[str, Any]]] = None) -> str:
        """Combine structural (NetworkX) context with reasoned ontological facts.

        Extends :meth:`retrieve_with_graph_context` by appending, when GraphDB is
        active, the reasoned SOMA/OCRA facts about the ontology terms mentioned in
        the query. Falls back transparently to the NetworkX-only context.

        Parameters
        ----------
        query : str
            The diagnostic / mission query.
        k : int
            Top vector elements to fetch.
        closure : bool
            Use the transitive dependency closure $\\Delta^{*}(n)$ (GraphRAG-$*$)
            instead of the one-hop $\\Delta(n)$.
        include_ancestors, ancestor_depth, collections, use_hypothesis_graphs, filters
            See :meth:`retrieve_with_graph_context` (upstream trigger chain,
            sources, hypothesis graphs and per-source metadata filters).

        Returns
        -------
        str
            The structural story enriched with reasoned ontology facts.
        """
        base_context = self.retrieve_with_graph_context(
            query, k=k, closure=closure,
            include_ancestors=include_ancestors, ancestor_depth=ancestor_depth,
            collections=collections, use_hypothesis_graphs=use_hypothesis_graphs,
            filters=filters)
        if not self.graphdb:
            return base_context

        ontology_terms = self._ontology_terms_in_query(query)
        if not ontology_terms:
            return base_context

        fact_blocks = [self.graphdb.facts_as_text(f"<{iri}>") for iri in ontology_terms]
        reasoned = "\n".join(fact_blocks)
        return (
            f"{base_context}\n\n"
            f"=== CONTEXTO ONTOLÓGICO RAZONADO (SOMA/OCRA, GraphDB) ===\n{reasoned}"
        )

    # ------------------------------------------------------------------ #
    # Verbalising a case: levels, detail, audience, interaction, provenance
    # ------------------------------------------------------------------ #
    def load_case(self, directory: str, evidence_source: Optional[str] = None,
                  hypothesis_source: Optional[str] = None, window_s: float = 2.0,
                  case_id: Optional[str] = None, layout: Any = None) -> "expl.Case":
        """Load one case folder, replacing the previous case.

        ``layout`` names the files of the folder (see :class:`explanation.CaseLayout`);
        by default ``hypotheses_detail_N.json``, ``conclusion.json`` and
        ``evidence/recording.txt`` (the Spanish names are also accepted).

        The hypotheses (richest detail file) go to the hypothesis source and the
        recording, split in ``window_s``-second windows, to an evidence source. The
        conclusion is kept apart in ``self.case.conclusion``: it is for scoring and is
        never given to the generator. Evidence goes only to a source with
        ``graph: none`` (or the one named) so it cannot pollute the ROS graph.
        """
        case = expl.load_case(directory, self.hypothesis_states, case_id, layout)
        hyp_src = hypothesis_source or (self._hypothesis_sources() or [None])[0]
        if hyp_src is None:
            raise ValueError("no hypothesis source configured")
        ev_src = evidence_source or next(
            (n for n, c in self.sources.items()
             if c.role == ROLE_EVIDENCE and c.graph == GRAPH_NONE), None)
        if case.evidence_text and ev_src is None:
            self._log_warning("The case has a recording but no evidence source with "
                              "graph: none exists; the recording is not indexed.")
        self.unload_case()
        for h in case.hypotheses:
            stored = self.store_hypothesis(
                h.text, hypothesis_id=h.id, source_type=h.type, graph=h.graph,
                state=h.state, check=h.check_at(3), probability=h.probability, source=hyp_src)
            if stored is None:
                raise ValueError(f"hypothesis {h.id} of '{directory}' was rejected "
                                 "(see the log)")
        if case.evidence_text and ev_src is not None:
            for i, (label, text) in enumerate(expl.recording_windows(case.evidence_text, window_s)):
                self.store_record(ev_src, text, {"case_id": case.case_id, "window": label},
                                  record_id=f"{case.case_id}::rec{i}")
        self.case = case
        self._case_sources = (hyp_src, ev_src)
        self._window_s = window_s
        self._log_info(f"Case '{case.case_id}' loaded: {len(case.hypotheses)} hypotheses"
                       f"{', recording' if case.evidence_text and ev_src else ''}.")
        return case

    def unload_case(self) -> None:
        """Remove the loaded case (hypotheses, graphs, recording) from every index.

        Hypothesis ids repeat from case to case, so two cases must never coexist.
        """
        if self.case is None:
            return
        hyp_src, ev_src = self._case_sources
        for h in self.case.hypotheses:
            if hyp_src in self.indexes:
                self.indexes[hyp_src].remove_where("hypothesis_id", h.id)
            self.hypotheses.pop(h.id, None)
            self.hypothesis_graphs.pop(h.id, None)
            self._delete_persisted_hypothesis_graph(h.id)
            if self.graph_rag.has_node(f"Hypothesis::{h.id}"):
                self.graph_rag.remove_node(f"Hypothesis::{h.id}")
        if ev_src in self.indexes:
            self.indexes[ev_src].remove_where("case_id", self.case.case_id)
        self.case = None

    def session(self, session_id: str) -> "expl.ExplanationSession":
        """The conversation ``session_id`` (created on first use)."""
        return self.sessions.setdefault(session_id, expl.ExplanationSession(session_id))

    def _evidence_context(self, question: str, k: int, names: List[str], mode: str) -> str:
        """Evidence / reference sections of the verbalisation context, each headed."""
        sections = []
        for n in names:
            cfg = self.sources[n]
            if (mode == "all" and self.case is not None and self.case.evidence_text
                    and n == self._case_sources[1]):
                ctx = "\n".join(f"- {t}" for _, t in expl.recording_windows(
                    self.case.evidence_text, self._window_s))
            else:
                ctx = self._source_context(n, question, k, closure=False,
                                           include_ancestors=False, ancestor_depth=None,
                                           use_hyp_graphs=False, where=None)
            sections.append(f"=== {cfg.title} ===\n{ctx or '(none retrieved)'}")
        return "\n\n".join(sections)

    def explain(self, question: str, audience: str = "user", interaction: str = "single",
                session: Optional[str] = None, detail: int = 3, levels: Any = None,
                collections: Optional[List[str]] = None,
                use_hypothesis_graphs: bool = False,
                k: int = 8, evidence: str = "retrieve",
                generate: Optional["expl.Generator"] = None, temperature: float = 0.0,
                num_ctx: int = 16384, seed: Optional[int] = 0,
                num_predict: Optional[int] = None,
                provenance_path: Optional[str] = None,
                tags: Optional[Dict[str, Any]] = None) -> "expl.ExplanationRecord":
        """Explain the loaded case to ``audience``; return the answer and its provenance.

        Parameters
        ----------
        audience : str
            ``"user"`` or ``"expert"`` (or a profile given in ``audiences``): same
            content, different wording, length and use of numbers.
        interaction : str
            ``"single"`` (one complete answer) or ``"follow_up"`` (a conversation:
            pass the same ``session`` id each turn; earlier turns go in the prompt).
        detail : int
            Detail of each hypothesis: 1 state, 2 + deciding check, 3 + parameters.
        levels : Any
            Restricts the hypotheses read, for ablations: ``[1, 3]`` / ``"N1,N3"`` (N1
            discarded, N2 open, N3 accepted, N4 the most probable). ``None`` (the
            default) = every hypothesis. To leave
            the hypotheses out (recording only) pass ``collections``
            without the hypothesis source.
        collections : Optional[List[str]]
            Sources to read (default: all). Evidence/reference sources are retrieved
            by similarity; the hypothesis source is rendered whole (see ``levels``)
            so that no hypothesis is lost to the retrieval ``k``.
        evidence : str
            ``"retrieve"`` (top-``k`` windows of the recording by similarity) or
            ``"all"`` (the whole recording, in order; mind ``num_ctx``).
        generate : Optional[Callable[[str], str]]
            Replaces the Ollama call (tests, other generators).
        temperature, num_ctx, seed, num_predict
            Generation settings, fixed so runs are comparable.
        provenance_path : Optional[str]
            JSONL file to which the record is appended.
        tags : Optional[Dict[str, Any]]
            Free labels stored in the record (e.g. a run key).
        """
        if self.case is None:
            raise ValueError("no case loaded: call load_case() first")
        profile = self.audiences.get(audience)
        if profile is None:
            raise ValueError(f"unknown audience '{audience}'; known: {list(self.audiences)}")
        if evidence not in ("retrieve", "all"):
            raise ValueError("evidence must be 'retrieve' or 'all'")
        names = [c for c in (collections or list(self.sources)) if c in self.sources]
        hyp_names = [n for n in names if self.sources[n].role == ROLE_HYPOTHESIS]
        # Sources with nothing indexed are skipped (an optional reference source).
        other = [n for n in names if self.sources[n].role != ROLE_HYPOTHESIS
                 and self.indexes[n].documents]
        wanted = expl.parse_levels(levels)

        parts: List[str] = []
        if other:
            parts.append(self._evidence_context(question, k, other, evidence))
        selected: List[expl.CaseHypothesis] = []
        if hyp_names:
            selected = expl.select_hypotheses(self.case, wanted)
            body = expl.render_hypotheses(
                self.case, selected, detail=detail, levels=wanted,
                show_probability=profile.show_probability,
                use_graphs=use_hypothesis_graphs)
            parts.append(f"=== {self.sources[hyp_names[0]].title} ===\n"
                         f"{body or '(none at the selected levels)'}")
        context = "\n\n".join(parts)

        sess = self.session(session) if (interaction == "follow_up" and session) else None
        if interaction == "follow_up" and session is None:
            raise ValueError("interaction='follow_up' needs a session id")
        turn = (len(sess.turns) + 1) if sess else 1
        shown_probability = (profile.show_probability and detail >= 2
                             and any(h.probability is not None for h in selected))
        prompt = expl.build_prompt(
            context=context, question=question, system_description=self.system_description,
            audience=profile, interaction=interaction,
            history=sess.history_text() if sess else "",
            rules=expl.state_rules(self.hypothesis_states, [h.state for h in selected]),
            probabilities_shown=shown_probability, has_hypotheses=bool(selected), turn=turn)

        if generate is None:
            kwargs: Dict[str, Any] = {"temperature": temperature, "num_ctx": num_ctx}
            if seed is not None:
                kwargs["seed"] = seed
            if num_predict:          # a cap on tokens (thinking included): stops a runaway loop
                kwargs["num_predict"] = num_predict
            model = ChatOllama(model=self.refinement_model, **kwargs)
            answer = expl.clean_answer(model.invoke(prompt).content)
        else:
            answer = expl.clean_answer(generate(prompt))
        if sess is not None:
            sess.add(question, answer)

        record = expl.ExplanationRecord(
            case_id=self.case.case_id, question=question, answer=answer, audience=audience,
            interaction=interaction, turn=turn, session_id=session, detail=detail,
            levels=list(wanted), collections=names, use_hypothesis_graphs=use_hypothesis_graphs,
            hypothesis_ids=[h.id for h in selected],
            hypothesis_states={h.id: h.state for h in selected}, context=context,
            prompt=prompt, model=self.refinement_model if generate is None else "custom",
            generation={"temperature": temperature, "num_ctx": num_ctx, "seed": seed,
                        "num_predict": num_predict,
                        "evidence": evidence, "k": k, "max_words": profile.max_words},
            case_decision=self.case.decision, tags=dict(tags or {}))
        if provenance_path:
            expl.append_jsonl(provenance_path, record)
        return record

    # ------------------------------------------------------------------ #
    # LLM refinement
    # ------------------------------------------------------------------ #
    def _state_rules(self) -> str:
        """One prompt line per configured state, according to its trust level."""
        how = {
            "supported": "verified as valid: you may use it as part of the explanation, "
                         "citing the observed evidence or the simulation behind it",
            "refuted": "ruled out: NEVER present it as the cause; if it is relevant, explain "
                       "why it was discarded, citing its deciding check",
            "open": "not decided: mention it only as an open possibility",
        }
        return "\n".join(f"  - '{s['label']}': {how[s['trust']]}."
                         for s in self.hypothesis_states.values())

    def _explain_prompt(self, graph_context: str, query: str) -> str:
        """General prompt: explains why any event happened, adapting its rules to the
        sections actually present in the context."""
        lines = [
            f"You are the explanation engine of {self.system_description}.",
            "Your goal is to explain, in a precise and grounded way, WHY the event or behaviour "
            "in the operator's question happened. It may be a failure, or a normal action or "
            "decision (e.g. why an action was taken or a question was asked).",
        ]
        if "[Ontology" in graph_context:
            lines.append(
                "Use ONLY the context below: event logs, '[Ontology Constraint]' lines (what each "
                "node depends on), '[Ontology Trigger Chain]' lines (which nodes invoke or "
                "orchestrate it, nearest first) and reasoned ontology facts. Trace the causal or "
                "decision chain across nodes. If the context does not contain the motive, say what "
                "is missing instead of inventing it.")
        else:
            lines.append(
                "Use ONLY the context below. Trace the causal or decision chain it supports. If "
                "the context does not contain the motive, say what is missing instead of "
                "inventing it.")
        for cfg in self.sources.values():
            if f"=== {cfg.title} ===" not in graph_context:
                continue
            if cfg.role == ROLE_EVIDENCE:
                lines.append(f"The section '{cfg.title}' holds observations of what happened: "
                             "it is the only evidence of the event itself.")
            elif cfg.role == ROLE_REFERENCE:
                lines.append(f"The section '{cfg.title}' is background knowledge, not an "
                             "observation of this event: use it only to interpret the evidence.")
            else:
                lines.append(
                    f"The section '{cfg.title}' holds hypotheses and simulation results that were "
                    "already verified before reaching you. Report the state of each one "
                    "faithfully; never upgrade, downgrade or re-judge it. Treat each state as "
                    "follows:\n" + self._state_rules() + "\n"
                    "Graph edges listed under a hypothesis carry that hypothesis's state. For "
                    "every hypothesis you use, cite the observed evidence or the deciding check "
                    "behind its state.")
        return ("\n".join(lines) + "\n\n"
                f"RECOVERED CONTEXT:\n{graph_context}\n\n"
                f"OPERATOR QUESTION: {query}\n\n"
                "EXPLANATION (Be technical, direct, and cite the sources and dependencies you rely on):")

    def refine_retrieved_response(self, graph_context: str, query: str,
                                  mode: str = "diagnosis") -> str:
        """Leverage a local LLM to refine the topological story into technical insights.

        Parameters
        ----------
        graph_context : str
            The string compiled by retrieve_with_graph_context.
        query : str
            The original query typed by the human operator.
        mode : str
            ``"diagnosis"`` (default, original fault root-cause prompt, kept so the
            published benchmark is reproducible) or ``"explain"`` (general prompt
            that explains *why* any event happened and adapts its rules to the
            sources, roles and hypothesis states present in the context).

        Returns
        -------
        str
            The refined, highly explainable technical answer.
        """
        ollama_model = ChatOllama(model=self.refinement_model)

        if mode == "explain":
            prompt = self._explain_prompt(graph_context, query)
        else:
            prompt = (
                f"You are the cognitive diagnostic engine of an autonomous robot running ROS2.\n"
                f"Your goal is to output a high-fidelity, explainable root-cause diagnosis based on the operator query.\n"
                f"Analyze the structural dependency constraints from the Ontology to trace cascading faults.\n\n"
                f"RECOVERED TOPOLOGICAL CONTEXT AND LOG HISTORY:\n"
                f"{graph_context}\n\n"
                f"OPERATOR QUERY / INCIDENT REPORT: {query}\n\n"
                f"EXPLAINABLE DIAGNOSIS (Be technical, direct, and leverage architectural dependencies):"
            )

        try:
            response = ollama_model.invoke(prompt)
            return response.content.strip()
        except Exception as e:
            return f"Failed to execute refinement prompt on local LLM instance: {e}"

    def export_graph_to_pyvis(self, filename: str = "robot_graphrag.html") -> None:
        """Compile and serialize the dynamic memory state into an interactive visual HTML sheet.

        Parameters
        ----------
        filename : str
            Output file location.
        """
        try:
            if Network is None:
                self._log_warning("pyvis is not installed; the HTML graph was not exported "
                                  "(pip install pyvis).")
                return
            net = Network(directed=True, height="750px", width="100%", bgcolor="#222222", font_color="white")
            net.barnes_hut(gravity=-1500, central_gravity=0.3, spring_length=120)

            for node, data in self.graph_rag.nodes(data=True):
                node_type = data.get('type', 'Robot')

                if node_type == 'Component':
                    color, size, shape = '#1e90ff', 28, 'dot'
                elif node_type == 'Node':
                    color, size, shape = '#00ced1', 22, 'dot'
                elif node_type == 'Function':
                    color, size, shape = '#ffd700', 18, 'dot'
                elif node_type == 'Log':
                    level = data.get('level', 'INFO')
                    color = '#ff4500' if level in ['ERROR', 'FATAL', 'WARN'] else '#ffa500'
                    size, shape = 14, 'triangle'
                elif node_type == 'Hypothesis':
                    trust = self._state_info(data.get('state'))['trust']
                    color = {'supported': '#2ecc71', 'refuted': '#e74c3c'}.get(trust, '#9b59b6')
                    size, shape = 20, 'diamond'
                else:
                    color, size, shape = '#ff4757', 32, 'dot'

                title = f"Type: {node_type}"
                if node_type == 'Log':
                    title = f"<b>LOG [{data.get('level')}]</b>:<br>{data.get('content')}"
                elif node_type == 'Hypothesis':
                    title = (f"<b>{data.get('source_type', 'hypothesis')}</b>, state: "
                             f"{self._state_info(data.get('state'))['label']}")

                net.add_node(node, label=node, title=title, color=color, size=size, shape=shape)

            for source, target in self.graph_rag.edges():
                relation = self.graph_rag.get_edge_data(source, target).get('relation', '')
                edge_color = ('#ffa500' if relation == 'DEPENDS_ON'
                              else '#9b59b6' if relation == 'HYPOTHESIZES_ABOUT' else '#888888')
                net.add_edge(source, target, label=relation, color=edge_color, arrows='to')

            net.write_html(filename)
            self._log_info(f"GraphRAG visualization successfully serialized to {filename}")
        except Exception as e:
            self._log_warning(f"Could not build PyVis visualization bundle: {e}")

    def _split_document(self, document: Document) -> List[Document]:
        """Split document instances into dense tokens."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )
        return splitter.split_documents([document])
