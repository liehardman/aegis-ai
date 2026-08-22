"""Tests for protocol dataset sanity + BM25 sparse vectorizer."""
from __future__ import annotations

import pytest

from app.services.protocol_data import PROTOCOLS, all_protocols
from app.services.qdrant_service import (
    bm25_sparse_vector,
    _tokenize,
    _hash_token,
    update_idf_index,
)


def test_protocols_have_required_fields():
    """Every protocol must have the payload schema fields the spec requires."""
    required = {"id", "title", "category", "trauma_types", "min_age", "max_age",
                "contraindications", "risk_level", "body", "key_terms", "source"}
    for p in PROTOCOLS:
        missing = required - set(p.keys())
        assert not missing, f"Protocol {p.get('id')} missing fields: {missing}"


def test_protocols_have_valid_risk_levels():
    valid = {"low", "medium", "high", "critical"}
    for p in PROTOCOLS:
        assert p["risk_level"] in valid, f"{p['id']} has invalid risk_level {p['risk_level']}"


def test_protocols_have_reasonable_age_ranges():
    for p in PROTOCOLS:
        assert 0 <= p["min_age"] <= 120, f"{p['id']} min_age out of range"
        assert 0 <= p["max_age"] <= 120, f"{p['id']} max_age out of range"
        assert p["min_age"] <= p["max_age"], f"{p['id']} min_age > max_age"


def test_protocols_cover_demo_scenarios():
    """Spec demo moment #1: crush injury. We must have at least one crush protocol."""
    all_trauma_types = set()
    for p in PROTOCOLS:
        all_trauma_types.update(p["trauma_types"])
    assert "crush" in all_trauma_types, "Must have crush trauma protocol for demo moment 1"


def test_all_protocols_returns_copies():
    """all_protocols() should return defensive copies, not the internal list."""
    p1 = all_protocols()
    p2 = all_protocols()
    assert p1 is not p2
    assert p1[0] is not p2[0]


def test_tokenize_lowercases_and_removes_stopwords():
    tokens = _tokenize("The Patient is CRASHING and has Severe BLEEDING")
    assert "the" not in tokens
    assert "is" not in tokens
    assert "patient" in tokens
    assert "crashing" in tokens
    assert "bleeding" in tokens


def test_tokenize_handles_medical_terms():
    tokens = _tokenize("Epinephrine 1:10000 IV push")
    assert "epinephrine" in tokens
    assert "10000" in tokens
    assert "push" in tokens


def test_hash_token_is_stable():
    """Same token must always hash to the same index."""
    h1 = _hash_token("epinephrine")
    h2 = _hash_token("epinephrine")
    h3 = _hash_token("atropine")
    assert h1 == h2
    assert h1 != h3


def test_hash_token_in_uint32_range():
    for token in ["epinephrine", "crush", "trauma", "CPR", "ATLS"]:
        h = _hash_token(token)
        assert 0 <= h < 2**31


def test_bm25_vector_returns_nonempty_for_real_text():
    update_idf_index(["crush injury resuscitation", "hemorrhagic shock treatment"])
    vec = bm25_sparse_vector("crush injury protocol")
    assert len(vec) > 0
    # Weights should be non-negative floats
    for idx, w in vec.items():
        assert isinstance(idx, int)
        assert w > 0


def test_bm25_vector_empty_for_stopwords_only():
    vec = bm25_sparse_vector("the a an of to in on")
    assert vec == {}


def test_update_idf_index_changes_weights():
    """After updating IDF with a larger corpus, BM25 weights should reflect
    reduced rarity of common terms."""
    update_idf_index(["crush injury resuscitation"])
    vec1 = bm25_sparse_vector("crush")
    update_idf_index(["crush injury resuscitation", "another crush case", "more crush data"])
    vec2 = bm25_sparse_vector("crush")
    # With more documents containing "crush", the IDF (and thus weight) drops
    # since the term is now more common.
    assert vec2[_hash_token("crush")] < vec1[_hash_token("crush")]
