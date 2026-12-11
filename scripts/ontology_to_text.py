#!/usr/bin/env python3
"""Turn an ontology (Turtle, RDF/XML...) into a folder of text records the `reference` source can read.

One record per named term that has a label or a comment: a class, a property or an individual, as
`Name (label) [kind]: comment. Subclass of P. Domain: D. Range: R. Observes: ...`. A record per term
(not one file for the whole ontology) means retrieval brings back only the few terms that match the
question. Only the vocabulary is read: nothing about any case. Deterministic and offline (needs rdflib).

  python3 scripts/ontology_to_text.py ../ontologies/insight_tbox.ttl experiments/ontology_insight
"""
import argparse
import json
import os
import re

import rdflib
from rdflib import BNode, Literal, URIRef
from rdflib.namespace import OWL, RDF, RDFS

# Relations worth stating in a record (besides the parents, domain and range).
EXTRA = {"observes": "Observes", "entailsObservation": "Entails observation",
         "checksProperty": "Checks", "ofParameter": "Of parameter", "inverseOf": "Inverse of",
         "allowedValue": "Allowed values"}


def _local(term) -> str:
    return re.split(r"[#/]", str(term))[-1]


def _words(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ").lower()


def _text(graph, subject, predicate):
    for o in graph.objects(subject, predicate):
        if isinstance(o, Literal) and str(o).strip() and (o.language in (None, "en")):
            return " ".join(str(o).split())
    return None


def _names(graph, subject, predicate):
    return sorted({_local(o) for o in graph.objects(subject, predicate)
                   if isinstance(o, URIRef) and not str(o).startswith(str(OWL))})


def _kind(graph, subject) -> str:
    types = {_local(t) for t in graph.objects(subject, RDF.type)}
    for key, label in (("Class", "class"), ("ObjectProperty", "object property"),
                       ("DatatypeProperty", "data property")):
        if key in types:
            return label
    return "individual of " + ", ".join(sorted(types - {"NamedIndividual"})) if types else "term"


def records(path: str):
    g = rdflib.Graph()
    g.parse(path)
    subjects = sorted({s for s in g.subjects() if isinstance(s, URIRef)}, key=str)
    for s in subjects:
        label, comment = _text(g, s, RDFS.label), _text(g, s, RDFS.comment)
        if not (label or comment):
            continue
        name = _local(s)
        text = f"{name} ({label or _words(name)}) [{_kind(g, s)}]"
        text += ": " + comment if comment else ""
        if comment and not comment.endswith("."):
            text += "."
        parents = _names(g, s, RDFS.subClassOf)
        if parents:
            text += f" Subclass of {', '.join(parents)}."
        sub_props = _names(g, s, RDFS.subPropertyOf)
        if sub_props:
            text += f" Sub-property of {', '.join(sub_props)}."
        for pred, word in (("domain", "Domain"), ("range", "Range")):
            vals = _names(g, s, getattr(RDFS, pred))
            if vals:
                text += f" {word}: {', '.join(vals)}."
        extra = {}
        for p_, o in g.predicate_objects(s):
            if _local(p_) in EXTRA and not isinstance(o, BNode):
                extra.setdefault(_local(p_), set()).add(_local(o) if isinstance(o, URIRef) else str(o))
        for key, word in EXTRA.items():
            if key in extra:
                text += f" {word}: {', '.join(sorted(extra[key])[:8])}."
        yield {"term": name, "text": text}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ontology")
    ap.add_argument("out_dir")
    a = ap.parse_args()
    recs = list(records(a.ontology))
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, "classes.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(recs, fh, ensure_ascii=False, indent=1)
    print(f"{len(recs)} terms -> {path}")


if __name__ == "__main__":
    main()
