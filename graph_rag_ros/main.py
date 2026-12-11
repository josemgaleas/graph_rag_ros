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

"""ROS2 Node Service wrapped around the Ontological GraphRAG pipeline.

This package is self-contained: the GraphRAG engine lives in ``graph_rag_ros.py``
and the only ROS interface it needs from outside is ``llm_interactions_msgs``
(the shared service/message definitions). The inputs are configurable sources (ROS
logs, reference databases, verified hypotheses...), not a fixed ROS schema.
"""

import json
import threading
from typing import Any, Dict, List, Optional, Tuple

import rclpy
from rcl_interfaces.msg import Log
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.exceptions import ParameterUninitializedException
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node

from llm_interactions_msgs.msg import Document, Metadata
from llm_interactions_msgs.srv import (
    RetrieveDocuments, RetrieveDocuments_Request, RetrieveDocuments_Response,
    StoreDocument, StoreDocument_Request, StoreDocument_Response
)

try:  # Installed package (ros2 run / launch).
    from .graph_rag_ros import (
        DEFAULT_SYSTEM_DESCRIPTION, GRAPH_ROS, HYPOTHESIS_SOURCE_TYPES, ROLE_HYPOTHESIS,
        RAGServer, load_config_file)
except ImportError:  # pragma: no cover - script executed from this directory.
    from graph_rag_ros import (
        DEFAULT_SYSTEM_DESCRIPTION, GRAPH_ROS, HYPOTHESIS_SOURCE_TYPES, ROLE_HYPOTHESIS,
        RAGServer, load_config_file)

# rcl_interfaces/Log level (numeric) <-> name.
LOG_LEVEL_NAMES = {
    10: 'DEBUG',
    20: 'INFO',
    30: 'WARN',
    40: 'ERROR',
    50: 'FATAL',
}
LOG_LEVEL_VALUES = {name: value for value, name in LOG_LEVEL_NAMES.items()}
LOG_LEVEL_VALUES['WARNING'] = 30


def _level_name(level: Any) -> str:
    """Normalize a numeric (int / numeric string) or textual level to a name."""
    try:
        return LOG_LEVEL_NAMES.get(int(level), 'INFO')
    except (TypeError, ValueError):
        name = str(level).upper()
        return 'WARN' if name == 'WARNING' else (name or 'INFO')


def _level_value(level: Any) -> int:
    """Normalize a level name or number to the uint32 used by ``Metadata``."""
    try:
        return int(level)
    except (TypeError, ValueError):
        return LOG_LEVEL_VALUES.get(str(level).upper(), 20)


class RAGService(Node):
    """ROS2 service node: ingests several kinds of input and answers with explanations."""

    def __init__(self) -> None:
        """Initialize the ROS2 interfaces and bind the inner GraphRAG database."""
        super().__init__('rag_service_node')

        # Declare node parameter schemas
        self.declare_parameter('embedding_model', 'all-MiniLM-L6-v2')
        self.declare_parameter('refinement_model', 'llama3')
        self.declare_parameter('chroma_directory', 'chroma_db')
        self.declare_parameter('top_k', 4)

        # Input sources. '' => the classic ROS setup (ROS logs + hypotheses). A
        # YAML/JSON file can declare any sources (name, role, graph, text_template,
        # directory), the hypothesis states, a custom ontology and the system
        # description; see README and examples/.
        self.declare_parameter('config_file', '')
        self.declare_parameter('system_description', '')
        # Source fed by the /rosout subscription ('' = do not subscribe to /rosout).
        self.declare_parameter('rosout_source', 'logs')
        # Only /rosout logs emitted from these functions are indexed.
        # Empty list (or ['']) => every log is indexed.
        self.declare_parameter('functions_filter', [''])
        # Folder with hypotheses (*.json / *.txt / *.md) for the first hypothesis source.
        self.declare_parameter('hypotheses_directory', '')

        # Explanation options (used when refine_rag=true).
        self.declare_parameter('explanation_mode', 'explain')
        self.declare_parameter('include_ancestors', True)
        self.declare_parameter('ancestor_depth', 0)  # 0 = whole upstream chain
        # Sources a query uses (['']/empty = all) and which hypothesis states it
        # may see (['']/empty = all states).
        self.declare_parameter('query_collections', [''])
        self.declare_parameter('query_hypothesis_states', [''])
        self.declare_parameter('use_hypothesis_graphs', False)

        # Verbalising a case (explanation_mode = 'verbalize'): what the generator
        # reads (all the hypotheses; detail 1..3 of each; optionally restricted to levels N1..N4), for whom (audience,
        # interaction) and how it is generated and recorded. A request can override
        # audience / interaction / session / detail / levels with the reserved key
        # "_explain" of RetrieveDocuments.filters.
        self.declare_parameter('case_directory', '')
        self.declare_parameter('case_evidence_source', '')
        self.declare_parameter('case_window_s', 2.0)
        self.declare_parameter('audience', 'user')
        self.declare_parameter('interaction', 'single')
        self.declare_parameter('hypothesis_levels', [''])
        self.declare_parameter('hypothesis_detail', 3)
        self.declare_parameter('evidence_mode', 'retrieve')
        self.declare_parameter('temperature', 0.0)
        self.declare_parameter('num_ctx', 16384)
        self.declare_parameter('seed', 0)                # -1 = no fixed seed
        self.declare_parameter('provenance_path', '')    # JSONL, one line per answer

        # GraphDB (reasoned SOMA/OCRA ontology) — optional layer.
        self.declare_parameter('graphdb.enabled', False)
        self.declare_parameter('graphdb.base_url', 'http://localhost:7200')
        self.declare_parameter('graphdb.repository', 'mo')
        self.declare_parameter('graphdb.timeout', 30)

        def _str(name: str) -> str:
            return self.get_parameter(name).get_parameter_value().string_value

        def _strs(name: str) -> List[str]:
            # An empty list in a YAML parameter file arrives as "not set": treat it as [].
            try:
                value = self.get_parameter(name).get_parameter_value().string_array_value
            except ParameterUninitializedException:
                return []
            return [v for v in value if v]

        self.top_k = self.get_parameter('top_k').get_parameter_value().integer_value
        self.functions_filter: List[str] = _strs('functions_filter')
        self.explanation_mode = _str('explanation_mode')
        self.include_ancestors = self.get_parameter('include_ancestors').get_parameter_value().bool_value
        self.ancestor_depth = self.get_parameter('ancestor_depth').get_parameter_value().integer_value
        self.use_hypothesis_graphs = self.get_parameter('use_hypothesis_graphs').get_parameter_value().bool_value
        self.query_hypothesis_states: List[str] = _strs('query_hypothesis_states')

        graphdb_config = {
            'enabled': self.get_parameter('graphdb.enabled').get_parameter_value().bool_value,
            'base_url': self.get_parameter('graphdb.base_url').get_parameter_value().string_value,
            'repository': self.get_parameter('graphdb.repository').get_parameter_value().string_value,
            'timeout': self.get_parameter('graphdb.timeout').get_parameter_value().integer_value,
        }

        # Optional configuration file (sources, states, ontology, description).
        cfg: Dict[str, Any] = load_config_file(_str('config_file')) if _str('config_file') else {}
        ontology = cfg.get('ontology')
        if isinstance(ontology, str) and ontology != 'none':
            ontology = load_config_file(ontology)
        system_description = (_str('system_description') or cfg.get('system_description')
                              or DEFAULT_SYSTEM_DESCRIPTION)

        # Initialize core GraphRAG engine instance
        self.rag_server = RAGServer(
            embedding_model_name=_str('embedding_model'),
            refinement_model_name=_str('refinement_model'),
            chroma_path=_str('chroma_directory'),
            graphdb_config=graphdb_config,
            logger=self.get_logger(),
            sources=cfg.get('sources'),
            hypothesis_states=cfg.get('hypothesis_states'),
            ontology=ontology,
            system_description=system_description,
            audiences=cfg.get('audiences'),
        )
        sources = self.rag_server.sources
        self.get_logger().info(
            'Sources: ' + ', '.join(f'{n} ({c.role}, graph={c.graph})' for n, c in sources.items()))

        # The graph and the BM25 index are mutated on ingestion while queries read
        # them; services and /rosout run on a multithreaded executor, so serialize.
        self._rag_lock = threading.RLock()

        # Sources a query uses.
        requested = _strs('query_collections')
        unknown = [c for c in requested if c not in sources]
        if unknown:
            self.get_logger().warning(
                f"Ignoring unknown query_collections {unknown}; configured sources: {list(sources)}.")
        self.query_collections: List[str] = [c for c in requested if c in sources] or list(sources)

        # Folders declared per source, plus the shorthand parameter for hypotheses.
        hyp_sources = [n for n, c in sources.items() if c.role == ROLE_HYPOTHESIS]
        with self._rag_lock:
            for name, scfg in sources.items():
                if scfg.directory:
                    self.rag_server.load_directory(name, scfg.directory)
            if _str('hypotheses_directory'):
                if hyp_sources:
                    self.rag_server.load_hypotheses_from_directory(
                        _str('hypotheses_directory'), source=hyp_sources[0])
                else:
                    self.get_logger().warning('hypotheses_directory set but no hypothesis source is configured.')

        # /rosout feeds one evidence/reference source (none if rosout_source = '').
        rosout_source = _str('rosout_source')
        self.rosout_source: Optional[str] = None
        if rosout_source:
            if rosout_source in sources and sources[rosout_source].role != ROLE_HYPOTHESIS:
                self.rosout_source = rosout_source
            else:
                self.get_logger().warning(
                    f"rosout_source '{rosout_source}' is not an evidence/reference source; "
                    "not subscribing to /rosout.")
        if self.rosout_source:
            if self.functions_filter:
                self.get_logger().info(f'functions_filter: only indexing {self.functions_filter}')
            else:
                self.get_logger().warning('functions_filter is empty; every /rosout log will be indexed.')

        # Verbalisation settings (explanation_mode = 'verbalize').
        self.verbalize_defaults: Dict[str, Any] = {
            'audience': _str('audience'),
            'interaction': _str('interaction'),
            'levels': _strs('hypothesis_levels') or None,
            'detail': self.get_parameter('hypothesis_detail').get_parameter_value().integer_value,
            'evidence': _str('evidence_mode'),
            'temperature': self.get_parameter('temperature').get_parameter_value().double_value,
            'num_ctx': self.get_parameter('num_ctx').get_parameter_value().integer_value,
            'provenance_path': _str('provenance_path') or None,
        }
        seed = self.get_parameter('seed').get_parameter_value().integer_value
        self.verbalize_defaults['seed'] = None if seed < 0 else seed
        self.case_window_s = self.get_parameter('case_window_s').get_parameter_value().double_value
        if _str('case_directory'):
            try:
                with self._rag_lock:
                    self.rag_server.load_case(
                        _str('case_directory'), evidence_source=_str('case_evidence_source') or None,
                        window_s=self.case_window_s)
            except (OSError, ValueError) as e:
                self.get_logger().error(f"Could not load case '{_str('case_directory')}': {e}")

        callback_group = ReentrantCallbackGroup()

        # Wire up native /rosout system diagnostic log bus
        if self.rosout_source:
            self.log_subscription = self.create_subscription(
                Log,
                '/rosout',
                self._rosout_callback,
                10,
                callback_group=callback_group
            )

        # Initialize ROS2 interfaces
        self.store_service = self.create_service(
            StoreDocument,
            'store_document',
            self._store_document_callback,
            callback_group=callback_group
        )

        self.retrieve_service = self.create_service(
            RetrieveDocuments,
            'retrieve_documents',
            self._retrieve_documents_callback,
            callback_group=callback_group
        )

        self.get_logger().info('ROS2 GraphRAG Service operating with Ontological context loops.')

    def _rosout_callback(self, msg: Log) -> None:
        """Asynchronously capture log streams and link messages to the graph skeleton."""
        # Break cyclic recording from this node's internal stdout reporting
        if msg.name == self.get_name():
            return
        # Only index the configured functions (empty filter => index everything).
        if self.functions_filter and msg.function not in self.functions_filter:
            return

        metadata = {
            'source': 'rosout',
            'node_name': msg.name,
            'node_function': msg.function,
            'log_level': _level_name(msg.level),
            'file': msg.file,
            'line': str(msg.line)
        }

        self._execute_storage(self.rosout_source, msg.msg, metadata, msg.name)

    @staticmethod
    def _json_payload(content: str) -> Optional[Dict[str, Any]]:
        """``content`` as a JSON object with a ``text`` key (rich record), else ``None``."""
        stripped = content.strip()
        if stripped.startswith('{'):
            try:
                data = json.loads(stripped)
            except ValueError:
                return None
            if isinstance(data, dict) and isinstance(data.get('text'), str):
                return data
        return None

    def _store_document_callback(
        self,
        request: StoreDocument_Request,
        response: StoreDocument_Response
    ) -> StoreDocument_Response:
        """Store a document into the source named by ``metadata.source``.

        * ``metadata.source`` = a configured source name selects it. Any other value
          falls back to the /rosout source (the original behaviour).
        * ``content`` may be a JSON object with a ``text`` key to send a rich record:
          extra keys become metadata (evidence/reference) or hypothesis fields
          (``id``, ``type``, ``state``, ``check``, ``probability``, ``about_nodes``,
          ``graph``).
        * Legacy convention kept: ``source`` = ``hypothesis`` / ``simulation`` goes to the
          first hypothesis source; ``node_name`` lists the nodes it is about (comma
          separated) and ``node_function`` is the hypothesis id.
        """
        document = request.document
        md = document.metadata
        sources = self.rag_server.sources
        if md.source == 'case':   # content = a case folder: replaces the loaded case
            try:
                with self._rag_lock:
                    case = self.rag_server.load_case(
                        document.content.strip(), window_s=self.case_window_s)
                response.success, response.message = True, f"Case '{case.case_id}' loaded"
            except (OSError, ValueError) as e:
                response.success, response.message = False, f'Could not load the case: {e}'
            return response
        cfg = sources.get(md.source)
        source_type = 'hypothesis'
        if cfg is None and md.source in HYPOTHESIS_SOURCE_TYPES:
            hyp = [c for c in sources.values() if c.role == ROLE_HYPOTHESIS]
            cfg, source_type = (hyp[0] if hyp else None), md.source
        payload = self._json_payload(document.content)

        try:
            if cfg is not None and cfg.role == ROLE_HYPOTHESIS:
                p = payload or {
                    'text': document.content,
                    'id': md.node_function or None,
                    'about_nodes': md.node_name.split(','),
                }
                about = p.get('about_nodes') or []
                if isinstance(about, str):
                    about = about.split(',')
                with self._rag_lock:
                    hyp_id = self.rag_server.store_hypothesis(
                        p.get('text', ''), hypothesis_id=p.get('id') or None,
                        source_type=p.get('type', source_type), about_nodes=about,
                        graph=p.get('graph'), state=p.get('state'), check=p.get('check'),
                        probability=p.get('probability'), source=cfg.name)
                response.success = hyp_id is not None
                response.message = (f"Hypothesis '{hyp_id}' stored" if hyp_id
                                    else 'Failed to store hypothesis (see node log)')
                return response

            target = cfg.name if cfg is not None else (self.rosout_source or self.rag_server._primary)
            if target is None:
                response.success, response.message = False, 'No evidence source configured'
                return response
            if payload:
                text, extra = self.rag_server.record_from_item(payload)
            else:
                text, extra = document.content, {}
            if sources[target].graph == GRAPH_ROS:   # original ROS-log metadata and defaults
                metadata = {
                    'source': md.source or 'manual_injection',
                    'node_name': md.node_name or 'manual_injection',
                    'node_function': md.node_function or 'Unknown_Function',
                    'log_level': _level_name(md.log_level),
                }
            else:
                metadata = {k: v for k, v in
                            {'node_name': md.node_name, 'node_function': md.node_function}.items() if v}
            metadata.update(extra)
            success = self._execute_storage(target, text, metadata, metadata.get('node_name', ''))
            response.success = success
            response.message = ('Document stored successfully' if success
                                else 'Failed to store document')
        except Exception as e:
            self.get_logger().error(f'Error storing document: {e}')
            response.success, response.message = False, f'Error storing document: {e}'
        return response

    @staticmethod
    def _split_explain_options(request_filters: str) -> Tuple[Dict[str, Any], str]:
        """Take the reserved ``"_explain"`` object out of the request filters.

        Returns ``(options, remaining filters as JSON text)``. Options (all optional):
        ``audience``, ``interaction``, ``session``, ``detail``, ``levels``, ``graphs``.
        """
        if not request_filters:
            return {}, request_filters
        try:
            parsed = json.loads(request_filters)
        except ValueError:
            return {}, request_filters
        if not isinstance(parsed, dict) or '_explain' not in parsed:
            return {}, request_filters
        opts = parsed.pop('_explain')
        return (opts if isinstance(opts, dict) else {}), json.dumps(parsed)

    def _verbalize(self, query: str, k: int, opts: Dict[str, Any]) -> str:
        """Explain the loaded case (explanation_mode = 'verbalize'); return the answer."""
        kw = dict(self.verbalize_defaults)
        for key in ('audience', 'interaction', 'detail', 'levels', 'evidence'):
            if key in opts:
                kw[key] = opts[key]
        record = self.rag_server.explain(
            query, k=k, session=opts.get('session'), collections=self.query_collections,
            use_hypothesis_graphs=bool(opts.get('graphs', self.use_hypothesis_graphs)), **kw)
        return record.answer

    def _build_filters(self, request_filters: str) -> Optional[Dict[str, Dict[str, Any]]]:
        """Per-source metadata filters: the ``query_hypothesis_states`` default plus the
        request's JSON ``filters`` (``{"<source>": {"<key>": value | [values]}}``)."""
        filters: Dict[str, Dict[str, Any]] = {}
        if self.query_hypothesis_states:
            for name, c in self.rag_server.sources.items():
                if c.role == ROLE_HYPOTHESIS:
                    filters[name] = {'state': list(self.query_hypothesis_states)}
        if request_filters:
            try:
                parsed = json.loads(request_filters)
                if not isinstance(parsed, dict):
                    raise ValueError('not an object')
                for name, flt in parsed.items():
                    if name in self.rag_server.sources and isinstance(flt, dict):
                        filters.setdefault(name, {}).update(flt)
                    else:
                        self.get_logger().warning(f"Ignoring filter for '{name}': unknown source or not an object.")
            except ValueError as e:
                self.get_logger().warning(
                    f'Ignoring RetrieveDocuments.filters ({e}); expected {{"<source>": {{"<key>": value}}}}.')
        return filters or None

    def _retrieve_documents_callback(
        self,
        request: RetrieveDocuments_Request,
        response: RetrieveDocuments_Response
    ) -> RetrieveDocuments_Response:
        """Resolve queries by branching over vector indices or the Ontological pipeline."""
        query = request.query
        k = request.k if request.k > 0 else self.top_k
        refine_rag = request.refine_rag
        explain_opts, remaining_filters = self._split_explain_options(request.filters)
        filters = self._build_filters(remaining_filters)

        self.get_logger().info(f"Processing query pipeline ['{query}'] (LLM Refine: {refine_rag})")

        try:
            if refine_rag and self.explanation_mode == 'verbalize':
                # One call: select by level, render by detail, write for the audience and
                # record the provenance. The lock covers the whole call (offline cases:
                # nothing is being ingested while a case is explained).
                with self._rag_lock:
                    refined_response = self._verbalize(query, k, explain_opts)
                response.status = 'success'
                response.total_results = 1
                response.results = [self._create_document_msg({'content': refined_response})]
            elif refine_rag:
                # 1. Fetch graph context: NetworkX structural rules (+ upstream trigger
                #    chain), the selected sources and reasoned SOMA/OCRA facts when
                #    GraphDB is active.
                with self._rag_lock:
                    graph_context = self.rag_server.retrieve_with_reasoned_facts(
                        query, k=k,
                        include_ancestors=self.include_ancestors,
                        ancestor_depth=self.ancestor_depth,
                        collections=self.query_collections,
                        use_hypothesis_graphs=self.use_hypothesis_graphs,
                        filters=filters)

                # 2. Forward the structural context to the local LLM (outside the
                #    lock: it can take seconds and must not block ingestion).
                refined_response = self.rag_server.refine_retrieved_response(
                    graph_context, query, mode=self.explanation_mode)

                response.status = 'success'
                response.total_results = 1
                response.results = [self._create_document_msg({'content': refined_response})]
            else:
                # Pure semantic/keyword database (flat RAG track)
                with self._rag_lock:
                    raw_results_json = self.rag_server.retrieve_documents_multi(
                        query, k=k, collections=self.query_collections, filters=filters)
                result_dict = json.loads(raw_results_json)

                response.status = result_dict['status']
                response.total_results = result_dict['total_results']
                response.results = [
                    self._create_document_msg(doc_data)
                    for doc_data in result_dict.get('results', [])
                ]
        except Exception as e:
            self.get_logger().error(f"Critical execution error during retrieval loop processing: {e}")
            response.status = 'error'
            response.total_results = 0
            response.results = []

        return response

    def _execute_storage(self, source: str, content: str, metadata: Dict[str, Any],
                         node_name: str) -> bool:
        """Safely push a record to a source's collection."""
        try:
            with self._rag_lock:
                success = self.rag_server.store_record(source, content, metadata)
            if not success:
                self.get_logger().warning(f"Failed to store incoming record for source '{source}' ({node_name})")
            return success
        except Exception as e:
            self.get_logger().error(f'Error processing storage injection tracking thread: {e}')
            return False

    def _create_document_msg(self, doc_data: Dict[str, Any]) -> Document:
        """Map a retrieval result dictionary to a ``llm_interactions_msgs/Document``."""
        doc_msg = Document()
        doc_msg.id = 0
        doc_msg.content = str(doc_data.get('content', ''))

        metadata = Metadata()
        metadata.source = str(doc_data.get('source', 'rosout'))
        metadata.node_name = str(doc_data.get('node_name', ''))
        metadata.node_function = str(doc_data.get('node_function', ''))
        metadata.log_level = _level_value(doc_data.get('log_level', 'INFO'))
        doc_msg.metadata = metadata
        return doc_msg

    def destroy_node(self) -> None:
        """ROS2 destruction hook. Trigger visual PyVis serialization upon thread destruction."""
        self.get_logger().info('Destroying node instance. Compiling active GraphRAG memory layout...')
        self.rag_server.export_graph_to_pyvis("robot_graphrag.html")
        super().destroy_node()


def main(args: Optional[Any] = None) -> None:
    rclpy.init(args=args)
    rag_node = None

    try:
        rag_node = RAGService()
        executor = MultiThreadedExecutor()
        executor.add_node(rag_node)
        executor.spin()
    except KeyboardInterrupt:
        print('KeyboardInterrupt caught. Commencing safe shutdown sequence.')
    except ExternalShutdownException:
        print('ExternalShutdownException caught. Commencing clean termination context.')
    except Exception as e:
        print(f'RAG Service node experienced an unhandled critical fault runtime: {e}')
    finally:
        if rag_node is not None:
            rag_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
