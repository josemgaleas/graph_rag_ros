# graph_rag_ros

![ROS2](https://img.shields.io/badge/ros2-jazzy-blue?logo=ros&logoColor=white)
![License](https://img.shields.io/github/license/grupo-avispa/rag_ros)

ROS 2 wrapper for Graph-based Retrieval-Augmented Generation (Graph-RAG) systems, providing integration with LangChain, NetworkX, and Ollama for ontology-aware question-answering and failure diagnosis on autonomous robots.

## Overview

This package is **self-contained** (it does not depend on any other RAG package; the only external ROS dependency is the shared `llm_interactions_msgs` interface definitions). It combines a hybrid log index with a dynamic knowledge graph that mirrors the robot's static ontology and causal execution topology. It uses a Chroma vector store with HuggingFace embeddings for semantic search and a BM25 retriever for keyword-based search, fused via an `EnsembleRetriever` (40% BM25 + 60% vector). A NetworkX `DiGraph` captures component hierarchies, ROS 2 node dependencies, and runtime-discovered nodes. On every query, the system can optionally traverse the graph and forward a structured topological context to a local Ollama model for explainable root-cause diagnosis.

**Features:**
- **Static Robot Ontology**: Bootstrapped at startup with hardware components, ROS 2 nodes, and dependency edges
- **Dynamic Graph Expansion**: Runtime-discovered nodes (those not in the ontology) are automatically added to the graph
- **Hybrid Search**: Ensemble retrieval combining BM25 (40%) and Chroma vector similarity (60%)
- **Two Retrieval Modes**: Standard flat RAG or graph-context-aware retrieval with LLM refinement
- **Reasoned Ontology Layer (optional)**: When enabled, enriches retrieval with reasoned SOMA/OCRA facts from a GraphDB triplestore holding the pruned domain ontology (`MO_pruned.owl`) — SPARQL with OWL/RDFS+ inference. Degrades transparently to NetworkX-only if GraphDB is unavailable
- **Automatic Log Ingestion**: Subscribes to `/rosout` and indexes the logs emitted from the functions listed in `functions_filter` (empty list = all logs) with rich metadata
- **Generic Sources**: ROS logs, reference databases and verified hypotheses (with a state) live in separate collections with a role each; not tied to ROS (see *Sources, roles and hypothesis states*)
- **Case Verbalisation**: explains an episode whose cause is unknown from its verified hypotheses, at a chosen detail, for an audience (user/expert) and interaction (single turn / conversation), with per-answer provenance (see *Verbalising a case*)
- **Event Explanation**: Explains why any event happened (failures and normal decisions), using the downstream dependencies and the upstream trigger chain (`include_ancestors`, `ancestor_depth`) of each retrieved node
- **ROS 2 Service Interface**: `retrieve_documents` and `store_document` services
- **Graph Visualization**: Exports an interactive PyVis HTML graph on node shutdown
- **Ontology Visualizer**: Standalone script to visualize the static ontology

**Keywords:** ROS2, Graph-RAG, LangChain, Vector Store, Semantic Search, Knowledge Graph, Robot Ontology, Failure Diagnosis

**Authors:**
- José Galeas Merchán

The graph_rag_ros package has been tested under [ROS2] Jazzy on [Ubuntu] 24.04. This is research code, expect that it changes often and any fitness for a particular purpose is disclaimed.

## Installation

### Building from Source

#### Dependencies

- [Robot Operating System (ROS) 2](https://docs.ros.org/en/jazzy/) (middleware for robotics)
- [llm_interactions_msgs](https://github.com/grupo-avispa/llm_interactions_msgs) (Custom ROS 2 messages for LLM interactions)
- [LangChain](https://www.langchain.com/) (Framework for LLM applications)
- [Chroma](https://www.trychroma.com/) (Vector store for embeddings)
- [HuggingFace Transformers](https://huggingface.co/transformers/) (Pre-trained embeddings)
- [NetworkX](https://networkx.org/) (Graph data structures and algorithms)
- [Ollama](https://ollama.ai/) (Local LLM inference for document refinement)
- [PyVis](https://pyvis.readthedocs.io/) (Interactive graph visualization)
- [GraphDB](https://graphdb.ontotext.com/) (optional — triplestore for the reasoned SOMA/OCRA ontology layer; accessed via `requests` + SPARQL)

Install Python dependencies with:

```bash
pip install -r requirements.txt
```

#### Building

To build from source, clone the latest version from the repository into your colcon workspace and compile the package using:

```bash
cd colcon_workspace/src
git clone https://github.com/grupo-avispa/graph_rag_ros.git
cd ../
rosdep install -i --from-path src --rosdistro jazzy -y
colcon build --symlink-install
```

## Usage

Run the Graph-RAG service node with:

```bash
ros2 launch graph_rag_ros default.launch.py
```

To use a custom parameters file:

```bash
ros2 launch graph_rag_ros default.launch.py params_file:=/path/to/params.yaml
```

### With the reasoned ontology layer (GraphDB)

This variant enriches diagnoses with reasoned SOMA/OCRA facts. **Prerequisites**
(one-time setup, see the full runbook in `src/knowledge/INSTRUCTIONS.md`):

1. **Prune** the domain ontology into `MO_pruned.owl`:
   ```bash
   cd ../ontologies/prune && ./bootstrap_robot.sh && python3 prune.py
   ```
2. **Start GraphDB** and create the `mo` repository (RDFS-Plus ruleset):
   ```bash
   docker run -d --name graphdb -p 7200:7200 \
     -v graphdb_data:/opt/graphdb/home ontotext/graphdb:10.6.4
   # create repo 'mo' (see INSTRUCTIONS.md Step 3)
   ```
3. **Load** the pruned ontology into GraphDB:
   ```bash
   python3 scripts/load_ontology_to_graphdb.py \
     --ontology ../ontologies/MO_pruned.owl --repository mo
   ```
4. **Enable** the layer in `params/params.yaml` (`graphdb.enabled: true`) and launch:
   ```bash
   ros2 launch graph_rag_ros default.launch.py
   ```

On startup you'll see `Capa ontológica GraphDB activa (repo 'mo')`. If GraphDB is
down, the node logs a warning and continues with the NetworkX graph only. After
re-pruning, just re-run step 3 — the Docker container does **not** need restarting.

> Quick check without ROS: `python3 graph_rag_ros/graphdb_client.py` is a library,
> but you can test the layer with the snippet in `INSTRUCTIONS.md` ("Prueba rápida
> sin ROS").

## Nodes

### graph_rag_node

ROS 2 service node that manages the hybrid vector index and ontological knowledge graph. Internally named `rag_service_node`.

#### Subscribed Topics

* **`/rosout`** ([rcl_interfaces/msg/Log])

    Captures ROS 2 log messages (only those whose `function` is in `functions_filter`; all of them if the list is empty) and automatically stores them in the vector database with extracted metadata (`node_name`, `node_function`, `log_level`). Messages from the node itself are filtered out to avoid cyclic recording.

#### Services

* **`retrieve_documents`** ([llm_interactions_msgs/srv/RetrieveDocuments])

    Retrieve relevant documents from the vector database. Supports two modes controlled by the `refine_rag` flag.

    **Request:**
    - `query` (string): The diagnostic search phrase
    - `k` (int32): Number of documents to retrieve (`<= 0` uses the `top_k` parameter)
    - `filters` (string): Currently ignored (a warning is logged)
    - `refine_rag` (bool): When `true`, performs graph-context-aware retrieval and forwards the result to the Ollama refinement model for an explainable diagnosis. When `false`, returns raw retrieved documents from the hybrid retriever.

    **Response:**
    - `status` (string): `"success"` or `"error"`
    - `total_results` (int32): Number of documents returned
    - `results` (Document[]): Retrieved documents. In `refine_rag=true` mode, a single document containing the LLM-generated diagnosis is returned.

* **`store_document`** ([llm_interactions_msgs/srv/StoreDocument])

    Manually store a document in the vector database. Useful for injecting context that is not sourced from `/rosout`.

    **Request:**
    - `document` (Document): `content` is the text to store; `metadata` carries `source`, `node_name`, `node_function` and `log_level`

    **Response:**
    - `success` (bool): Operation success status

#### Parameters

* **`embedding_model`** (string, default: `"all-MiniLM-L6-v2"`)

    HuggingFace sentence-transformer model used for dense embeddings.

* **`refinement_model`** (string, default: `"qwen3:8b"`)

    Ollama model used for LLM-based refinement in `refine_rag=true` mode. Use a
    larger model (`qwen3:8b`, `gemma2:9b`) for higher-fidelity diagnoses, or a
    small one (`qwen3:0.6b`) to prioritize latency on the robot.

* **`chroma_path`** (string, default: `"chroma_db"`)

    Directory where the Chroma vector database persistence data is stored.

* **`top_k`** (int, default: `4`)

    Number of top documents to retrieve per query.

* **`graphdb.enabled`** (bool, default: `false`)

    Enables the reasoned ontology layer. When `true`, `refine_rag=true` queries are
    enriched with reasoned SOMA/OCRA facts from GraphDB. When `false` (or if GraphDB
    is unreachable), the node runs with the NetworkX graph only.

* **`graphdb.base_url`** (string, default: `"http://localhost:7200"`)

    GraphDB server URL.

* **`graphdb.repository`** (string, default: `"mo"`)

    Repository holding the pruned ontology (`MO_pruned.owl`), loaded with an
    inference ruleset (RDFS-Plus).

* **`graphdb.timeout`** (int, default: `30`)

    HTTP timeout (seconds) for SPARQL requests.

## Graph-RAG Architecture

The system maintains a directed knowledge graph (`nx.DiGraph`) that captures:

1. **Static Robot Ontology**: Loaded at initialization, including:
   - Hardware/software components (`Platform_Base`, `Navigation_System`, `Perception_System`, `Audio_Interface`, `Cognitive_Decision_System`)
   - ROS 2 nodes mapped to their component (e.g., `amcl` → `Navigation_System`)
   - Causal dependency edges between nodes (e.g., `bt_navigator` → `planner_server`)

2. **Dynamic Context**: Expanded at runtime through:
   - Automatic ingestion of `/rosout` log messages
   - Discovery of nodes not present in the static ontology (added with `RUNS_DYNAMIC_NODE` relation)
   - Function-scope nodes linked via `EXECUTES` and `GENERATED` edges

3. **Graph Edges and Relations**:
   | Relation | Meaning |
   |---|---|
   | `HAS_COMPONENT` | Robot → component subsystem |
   | `RUNS_NODE` | Component → ROS 2 node |
   | `DEPENDS_ON` | Node → node (causal dependency) |
   | `RUNS_DYNAMIC_NODE` | Robot → runtime-discovered node |
   | `EXECUTES` | Node → function scope |
   | `GENERATED` | Function → log event instance |

### Static Ontology

The robot ontology is defined in `graph_rag_ros/ontology.py`:

```
Robot
├── Platform_Base
│   ├── mira
│   └── laser_front
├── Navigation_System
│   ├── amcl
│   ├── map_server
│   ├── planner_server
│   ├── controller_server
│   ├── bt_navigator
│   └── semantic_navigation
├── Perception_System
│   ├── face_recognition
│   ├── detection_to_3d
│   └── object_with_region_node
├── Audio_Interface
│   └── audio/player_node
└── Cognitive_Decision_System
    ├── bt_executor
    └── langgraph_agent_node
```

Key dependency chain: `langgraph_agent_node` → `bt_executor` → `{semantic_navigation, face_recognition, audio/player_node}` → `bt_navigator` → `{planner_server, controller_server, amcl}` → `{map_server, laser_front, mira}`

## Example Usage

### Flat Retrieval (Standard RAG)

```bash
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments \
  "{query: 'gripper control error', refine_rag: false}"
```

### Graph-Context Retrieval with LLM Refinement

```bash
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments \
  "{query: 'navigation failure root cause', refine_rag: true}"
```

The `refine_rag: true` mode traverses the graph to find ontology constraints (e.g., `amcl` depends on `laser_front` and `mira`) and forwards a structured context story to the Ollama model, which returns an explainable technical diagnosis.

### Store a Document Manually

```bash
ros2 service call /store_document llm_interactions_msgs/srv/StoreDocument \
  "{document: {content: 'Gripper calibration failed at step 3', metadata: {source: 'manual', node_name: 'gripper_controller', node_function: 'apply_force', log_level: 40}}}"
```

## Sources, roles and hypothesis states

The package is **source-agnostic**: it stores heterogeneous inputs, each in its own Chroma collection (a *source*), and builds a labelled context for the LLM. Nothing assumes ROS: you can feed it only `/rosout`, only a people database, or any mix.

| Role | Meaning | How it is presented to the LLM |
|---|---|---|
| `evidence` | Observations of what happened (ROS logs, event records) | "the only evidence of the event itself" |
| `reference` | Background knowledge (a people database, manuals) | "background, not an observation of this event" |
| `hypothesis` | Explanations **already verified upstream**, each with a state | per state, see below |

A source also has an optional **graph adapter**: `ros_nodes` (each record becomes `Node -> Function -> Log` in a graph seeded from an ontology; this is the original behaviour) or `none` (just text and metadata). `text_template` decides how a record becomes indexed text, e.g. `"Person {name} (room {room}): {text}"`.

**Configure** with `config_file` (YAML/JSON; see `examples/people_assistant.yaml`): `sources`, `hypothesis_states`, `ontology` (`none`, or a mapping/path with `components`, `nodes`, `dependencies`, `root`) and `system_description` (what the LLM is told it explains). Without it, the default is the classic ROS setup: a `logs` source (`ros_nodes`, built-in robot ontology) plus an empty `hypotheses` source. Sources with nothing indexed are skipped, and a single evidence source is rendered without section headers.

**Inputs**
* `/rosout`: feeds the source named by `rosout_source` (`""` = do not subscribe), filtered by `functions_filter`.
* `store_document`: `metadata.source` = a source name selects it (any other value falls back to the `/rosout` source, as before). `content` may be a JSON object with a `text` key to send a rich record; its other keys become metadata (or hypothesis fields, below).
* Folders: set `directory` on a source (or `hypotheses_directory` for the first hypothesis source). `*.csv` (one record per row), `*.json` (object or list), `*.txt`/`*.md`. Records get deterministic ids, so reloading is idempotent.

### Hypotheses with a state

Hypotheses arrive verified; the package does **not** verify anything, it reports the state faithfully. Default states (customizable in `hypothesis_states`, each with `trust` = `supported` | `refuted` | `open` and a `label`):

| State | trust | The `explain` prompt says |
|---|---|---|
| `accepted` | supported | may be used in the explanation, citing the evidence behind it |
| `accepted_by_simulation` | supported | same, citing the simulation |
| `discarded_by_simulation` | refuted | ruled out: never the cause; explain why, citing the check |
| `discarded_by_evidence` | refuted | same, citing the observed evidence |

Hypothesis fields: `text`, `id`, `type` (`hypothesis`/`simulation`), `state`, `check` (what decided it), `probability`, `about_nodes` and an optional `graph`. An unknown `state` is **rejected**; a missing one is stored as "state not specified". The state is part of the indexed text (so even a flat search shows it) and of the metadata. In the context, hypotheses are listed accepted-first with their state, deciding check and probability.

```json
{"id": "H1", "type": "hypothesis", "state": "accepted_by_simulation",
 "check": "Replay with dropped laser scans reproduced the pose jump", "probability": 0.91,
 "text": "The front laser intermittently dropped scans, so amcl lost the pose.",
 "about_nodes": ["laser_front", "amcl"],
 "graph": {"edges": [{"source": "laser_front", "target": "amcl", "relation": "FEEDS_SCANS_TO"}]}}
```

At runtime send that JSON as `content` with `metadata.source` set to the hypothesis source (the graph can also travel this way):

```bash
ros2 service call /store_document llm_interactions_msgs/srv/StoreDocument \
  "{document: {content: '{\"id\": \"H1\", \"state\": \"discarded_by_evidence\", \"check\": \"no lateral jolt in the IMU\", \"text\": \"The robot was pushed sideways\"}', metadata: {source: 'hypotheses'}}}"
```

**Filtering by state.** `query_hypothesis_states: ["accepted"]` limits every query; `RetrieveDocuments.filters` takes per-source metadata filters as JSON, e.g. `{"hypotheses": {"state": ["discarded_by_evidence"]}}` ("what did you rule out?").

**Graphs.** The base graph is one NetworkX `DiGraph` seeded from the ontology (`graph_rag_ros/ontology.py` by default) plus runtime log events. Each hypothesis may carry **its own graph**, kept apart (`RAGServer.hypothesis_graphs[id]`, persisted as JSON in `<chroma_directory>_hypothesis_graphs/`) and never merged into the base graph, so a conjectured edge cannot change the `DEPENDS_ON` descendants/ancestors. The hypothesis appears in the base graph as a `Hypothesis` node (green = supported, red = refuted) linked by `HYPOTHESIZES_ABOUT`. With `use_hypothesis_graphs: true` its edges are added to the context, marked `already in ontology` or `not in ontology` and carrying the hypothesis state. Keep it `false` to compare explanations with and without the graph.

After a restart the BM25 indices, the hypothesis registry and the hypothesis graphs are rebuilt from disk.

### Using it as before (ROS only)

Yes: use `params/params_ros_only.yaml`. It sets the default sources (ROS logs only), `query_collections: ["logs"]`, `explanation_mode: "diagnosis"` (the original prompt) and `include_ancestors: false`. The context, the flat-retrieval JSON and the diagnosis prompt are then identical to the pre-generic versions (checked byte for byte; the only difference is that `closure` dependency lists are now sorted, they used to come out in random order).

```bash
ros2 launch graph_rag_ros default.launch.py params_file:=$(ros2 pkg prefix graph_rag_ros)/share/graph_rag_ros/params/params_ros_only.yaml
```

## Verbalising a case (explaining without knowing the cause)

For an episode whose cause the system could not perceive, a diagnosis leaves several hypotheses, each with a **state** (discarded by the recorded data, accepted by simulation, simulated without enough support, not simulable...). `explanation_mode: "verbalize"` turns them into an explanation that says only what the diagnosis established: the cause if one was accepted, otherwise that it cannot be determined, what was ruled out and what remains open. Logic in `graph_rag_ros/explanation.py` (pure Python, testable without LangChain or ROS); example config `examples/case_verbalisation.yaml`, parameters `params/params_verbalize.yaml`.

**The explanation always starts from the whole outcome of the diagnosis**: every hypothesis of the case, in every state, is read. What you choose is **how much is said about each one** (`detail`) and for whom.

**A case** is a folder (names configurable with a `layout`; defaults below, Spanish equivalents also accepted): `hypotheses_detail_{1,2,3}.json` (the same hypotheses with more detail), `conclusion.json` and `evidence/recording.txt`. `load_case(folder)` replaces the previous case (hypothesis ids repeat from case to case) and keeps the **conclusion apart**: it is the expected answer, used only to evaluate (`ExplanationRecord.case_decision`), never part of the prompt. The recording is indexed in time windows (`case_window_s`), in an evidence source with `graph: none`.

| You choose | Parameter / argument | Values |
|---|---|---|
| How much of each hypothesis | `detail` | `1` its **state** (what happened to it) · `2` + the **check** that decided it (and its probability) · `3` + the **parameters** of the simulated cause |
| What is read | `collections` | with the hypothesis source: **all** the hypotheses (the default). Without it (recording only): no hypotheses |
| Format | `use_hypothesis_graphs` | text only / + the graph of each hypothesis |
| For whom | `audience` | `user` (plain words, first person, headline first: the accepted cause or "I can't confirm what caused it", then at most one sentence "I could rule out A, but not C"; no ids, times or numbers; ≤45 words) · `expert` (identifiers, checks with values, parameters, ~260 words); override or add in `audiences:` |
| Interaction | `interaction` | `single` (one complete answer) · `follow_up` (a `session`: earlier turns go in the prompt; answers only what is asked, without repeating) |
| Reproducibility | `temperature`, `num_ctx`, `seed`, `num_predict` | fixed (node defaults 0 / 16384 / 0 / none; `params_verbalize.yaml` uses 0 / 32768 / 0; `num_predict` caps a runaway generation) |
| Restricting the hypotheses (an ablation) | `levels` | `N1` discarded by the recorded data · `N2` simulated without support, or not simulable · `N3` accepted · `N4` the most probable by `probability` (a selection, can be false). Default: all |

The hypotheses are **rendered whole** (not retrieved by similarity), so none is lost to `top_k`; only the recording and the reference (ontology) sources are retrieved, and that retrieval returns at most seven fragments (Chroma k=3 + BM25 k=4), `top_k` only trims it. Order: supported, open, then refuted. A state's class comes from its `level` key in `hypothesis_states`. One prompt policy for every detail and audience (name a cause only if accepted; say what was discarded and what stays open; "cannot be determined" otherwise; a probability on a non-accepted hypothesis is not evidence); the audience only changes wording and length. At detail 1 the expert is told not to supply checks or values the context does not contain.

```python
rag.load_case("data/case_2")                       # or load_case(folder, layout={"detail": "h_{n}.json"})
rec = rag.explain("Why did you lose the bottle?", audience="expert",
                  detail=3, provenance_path="explanations.jsonl")
print(rec.answer)            # rec.context / rec.prompt / rec.hypothesis_ids: what it read
rag.explain("And the camera?", audience="user", interaction="follow_up", session="s1")
rag.explain("What happened?", collections=["recording"])     # no hypotheses: the recording only
```

Every call returns an `ExplanationRecord` (question, answer, audience, interaction, turn, detail, hypotheses read with their states, exact context and prompt, generation settings, case decision) and, with `provenance_path`, appends it as a JSON line. At runtime the same options travel in `RetrieveDocuments.filters` under the reserved key `"_explain"` (`audience`, `interaction`, `session`, `detail`, `levels`, `graphs`), and `store_document` with `metadata.source = "case"` and a folder as `content` loads another case.

Nothing in `explain` calls a judge model, reads the conclusion or reads any ground truth.

### Running it from ROS: `params/params_verbalize.yaml`

Prerequisites: Ollama running with the generator model (`ollama pull qwen3:8b`) and, to read an ontology, `pip install rdflib`.

```bash
# 1. (optional) the ontology as one text record per term
python3 scripts/ontology_to_text.py my_ontology.ttl /abs/path/my_ontology_text/
# 2. in examples/case_verbalisation.yaml add   directory: /abs/path/my_ontology_text   under the `ontology` source
# 3. in params/params_verbalize.yaml set config_file (abs. path to that yaml) and case_directory (a case folder)
ros2 launch graph_rag_ros default.launch.py params_file:=$(ros2 pkg prefix graph_rag_ros)/share/graph_rag_ros/params/params_verbalize.yaml
# 4. ask (any field of the answer's setup can be overridden per call with the reserved "_explain" key)
ros2 service call /retrieve_documents llm_interactions_msgs/srv/RetrieveDocuments \
  "{query: 'Why did you lose the bottle?', refine_rag: true, filters: '{\"_explain\": {\"audience\": \"expert\", \"detail\": 2}}'}"
# another case without restarting:
ros2 service call /store_document llm_interactions_msgs/srv/StoreDocument \
  "{document: {content: '/abs/path/data/case_2', metadata: {source: 'case'}}}"
```

`_explain` accepts `audience`, `interaction`, `session`, `detail`, `levels`, `evidence` (`all` | `retrieve`) and `graphs` (true/false). The answer, the exact prompt and everything the model read go to `provenance_path`.

What each parameter of `params_verbalize.yaml` means:

| Parameter | Value in the file | Meaning |
|---|---|---|
| `top_k` | `8` | Maximum fragments of the **recording / ontology** that a query keeps. The retriever (Chroma k=3 + BM25 k=4) returns at most 7, so `top_k` only trims; raising it above 7 does nothing. It never affects the hypotheses (always all). Ignored for the recording when `evidence_mode: all` |
| `chroma_directory` | `./chroma_db_case` | Where the vector index is stored. Use one directory per case: `load_case` replaces the case's collections |
| `refinement_model` | `qwen3:8b` | Ollama model that writes the explanation (the generator) |
| `config_file` | `""` (**set it**) | Path to the sources/states config, normally `examples/case_verbalisation.yaml`: which sources exist (recording, ontology, hypotheses), their role, and how each hypothesis state is shown and classed N1–N3 |
| `rosout_source` | `""` | Source fed by `/rosout`. Empty = the node does not subscribe; the input is the recorded case |
| `explanation_mode` | `verbalize` | `verbalize` explains a diagnosed case (this section). `explain` / `diagnosis` are the log-based modes |
| `query_collections` | `["recording","hypotheses"]` | Sources a query reads. Add `"ontology"` to use the vocabulary; leave out `"hypotheses"` for a recording-only baseline |
| `graphdb.enabled` | `false` | GraphDB reasoning layer; not used for verbalisation |
| `case_directory` | `""` (**set it**) | Case folder loaded at startup (`hypotheses_detail_{1,2,3}.json`, `conclusion.json`, `evidence/recording.txt`; Spanish names also accepted). Empty = load later with `store_document` and `source: case` |
| `case_window_s` | `2.0` | The recording is indexed in windows of this many seconds (a window is the unit retrieved when `evidence_mode: retrieve`) |
| `audience` | `user` | `user`: plain words, first person, short, no identifiers or numbers. `expert`: identifiers, checks and figures, longer |
| `interaction` | `single` | `single`: one complete answer per question. `follow_up`: answers only what is asked, given the earlier turns of the `session` passed in `_explain` |
| `hypothesis_levels` | `[""]` | `[""]` / `[]` = **all** the hypotheses (the default). An ablation filter by class: `["N1","N3"]` (N1 discarded by the data, N2 open, N3 accepted, N4 most probable by probability) |
| `hypothesis_detail` | `3` | How much of each hypothesis is read: `1` its state · `2` + the check that decided it (and its probability) · `3` + the parameters of the simulated cause |
| `use_hypothesis_graphs` | `false` | `false`: each hypothesis as text. `true`: text + the graph of that hypothesis (only if the hypothesis carries one) |
| `evidence_mode` | `all` | `all`: the **whole recording** goes in the prompt. `retrieve`: only the `top_k` windows most similar to the question (2–4 windows in practice) |
| `temperature` | `0.0` | Generation temperature; `0` makes the answer repeatable |
| `num_ctx` | `32768` | Context window given to Ollama. **The whole prompt must fit**: with `evidence_mode: all` the prompt measured 13.8–15.7k tokens on four example cases (expert, detail 3, graphs on), so 16384 is too small and Ollama would silently drop the start of the prompt (the instructions). With `retrieve`, 16384 is enough. Costs VRAM |
| `seed` | `0` | Fixed seed (`-1` = none) |
| `provenance_path` | `./explanations.jsonl` | One JSON line per answer: question, answer, exact prompt, context, hypotheses read with their states, generation settings. `""` = do not record |

Not in `params_verbalize.yaml` but declared by the node: `case_evidence_source` (name of the source that receives the recording; default the first evidence source) and `system_description` (a sentence the prompt uses to say what the robot is).

### Ontology as a reference source

`scripts/ontology_to_text.py` turns an ontology (Turtle, RDF/XML...) into one text record per term (`Name (label) [kind]: comment. Subclass of ... Domain: ... Range: ...`), so the `reference` source retrieves only the few terms that match the question:

```bash
python3 scripts/ontology_to_text.py my_ontology.ttl my_ontology_text/     # needs rdflib
```

## Configuration File

The default parameters are defined in `params/params.yaml`:

```yaml
graph_rag_node:
  ros__parameters:
    top_k: 8
    use_hybrid_search: true
    chroma_directory: "./chroma_db"
    documents_directory: ""
    functions_filter: ['detection_callback', 'executeCallback', 'initializeGoalPose']
    refinement_model: "qwen3:8b"        # "qwen3:0.6b" for low latency
    explanation_mode: "explain"         # "explain" (any event) | "diagnosis" (original fault prompt)
    include_ancestors: true             # add the upstream trigger chain of each node
    ancestor_depth: 0                   # hops upwards; 0 = whole chain up to the orchestrator
    config_file: ""                     # sources / hypothesis states / ontology (see examples/)
    system_description: ""              # what the LLM explains (default: a ROS robot)
    rosout_source: "logs"               # source fed by /rosout ("" = no subscription)
    query_collections: ["logs", "hypotheses"]   # sources a query uses (empty = all)
    query_hypothesis_states: []         # e.g. ["accepted"]; empty = all states
    use_hypothesis_graphs: false        # add the graph of each retrieved hypothesis
    hypotheses_directory: ""            # folder with hypotheses loaded at startup
    graphdb:                            # reasoned ontology layer (optional)
      enabled: true
      base_url: "http://localhost:7200"
      repository: "mo"
      timeout: 30
```

## Utilities

### Ontology Visualizer

Generate a standalone interactive HTML visualization of the static robot ontology:

```bash
cd graph_rag_ros/graph_rag_ros
python3 visualize_ontology.py
```

This produces `static_ontology.html` — open it in any browser to explore the component hierarchy and dependency graph interactively. A pre-generated snapshot is included at `graph_rag_ros/static_ontology.html`.

### Runtime Graph Export

When the node shuts down, it automatically exports the current state of the knowledge graph (including all dynamically added nodes and log events) to `robot_graphrag.html` in the working directory. Node types are color-coded:

| Node type | Color | Description |
|---|---|---|
| Robot (root) | Red | System root node |
| Component | Blue | Hardware/software subsystem |
| Node | Cyan | ROS 2 node |
| Function | Gold | Execution function scope |
| Log (INFO) | Orange | Log event instance |
| Log (WARN/ERROR/FATAL) | Red-Orange | Critical log event |

## System Integration

The Graph-RAG system is designed to work within the broader NEMO system architecture:

- **Knowledge Management**: Maintains both semantic (vector) and structural (graph) knowledge
- **Failure Explainability**: Graph-aware retrieval traces cascading faults through ontology dependency edges
- **Component Awareness**: Understands robot hardware and software through the static ontology
- **Log Integration**: Automatically captures `/rosout` system logs with rich metadata

## License

This project is licensed under the Apache License 2.0. See the LICENSE file for details.

## References

- [ROS2 Documentation](https://docs.ros.org/en/jazzy/)
- [LangChain Documentation](https://python.langchain.com/)
- [Chroma Documentation](https://docs.trychroma.com/)
- [NetworkX Documentation](https://networkx.org/)
- [PyVis Documentation](https://pyvis.readthedocs.io/)

[Ubuntu]: https://ubuntu.com/
[ROS2]: https://docs.ros.org/en/jazzy/
[rcl_interfaces/msg/Log]: https://github.com/ros2/rcl_interfaces/blob/rolling/rcl_interfaces/msg/Log.msg
[llm_interactions_msgs/srv/RetrieveDocuments]: https://github.com/grupo-avispa/llm_interactions_msgs/blob/main/srv/RetrieveDocuments.srv
[llm_interactions_msgs/srv/StoreDocument]: https://github.com/grupo-avispa/llm_interactions_msgs/blob/main/srv/StoreDocument.srv
