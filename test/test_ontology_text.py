"""scripts/ontology_to_text.py: one text record per named term of a Turtle ontology."""
import importlib.util
import os

import pytest

pytest.importorskip("rdflib")
_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "ontology_to_text.py")
_spec = importlib.util.spec_from_file_location("ontology_to_text", _PATH)
ott = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ott)

TTL = """
@prefix ex: <http://example.org/o#> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
ex:Thing2 a owl:Class ; rdfs:label "thing two"@en ; rdfs:comment "Second thing."@en ;
    rdfs:subClassOf ex:Thing1 .
ex:checks a owl:ObjectProperty ; rdfs:label "checks"@en ;
    rdfs:domain ex:Thing2 ; rdfs:range ex:Thing1 .
ex:NoText a owl:Class .
"""


def test_one_record_per_term_with_text_only(tmp_path):
    f = tmp_path / "o.ttl"
    f.write_text(TTL)
    recs = {r["term"]: r["text"] for r in ott.records(str(f))}
    assert set(recs) == {"Thing2", "checks"}            # a term with no label or comment is skipped
    assert recs["Thing2"].startswith("Thing2 (thing two) [class]: Second thing.")
    assert "Subclass of Thing1." in recs["Thing2"]
    assert "Domain: Thing2." in recs["checks"] and "Range: Thing1." in recs["checks"]
