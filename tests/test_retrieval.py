from vidauth.cache import Cache, source_fingerprint
from types import SimpleNamespace

from vidauth.config import AdjudicationConfig, Config, RelationConfig, RetrievalConfig
from vidauth.retrieval.adjudicate import adjudicate_claim_relations
from vidauth.retrieval.search import LocalEvidenceIndex, load_corpus, run_retrieval
from vidauth.retrieval.relations import classify_relations
from vidauth.evaluation.dataset import (assign_grouped_splits, validate_split_isolation)
from vidauth.schemas import (AdjudicationResult, Claim, ClaimRelations, ClaimResult,
                             ClaimRetrieval, ClaimSource, EvidenceDocument, EvidenceRelation,
                             EvaluationSample, RetrievedEvidence, RelationResult,
                             RetrievalResult)
from vidauth.scheduler import run_pipeline
from vidauth.stages import stage_hash


def test_retrieval_ranks_local_documents_and_preserves_provenance():
    documents = [
        EvidenceDocument(
            doc_id="doc-london", title="London cafe opening", publisher="City Desk",
            url="https://example.test/london", text="A new cafe opened in London this week.",
            published_at="2026-11-01", collected_at="2026-11-03", source_type="news",
            license_note="metadata and excerpt permitted",
        ),
        EvidenceDocument(
            doc_id="doc-paris", title="Paris bridge reopens after flood", publisher="Wire Service",
            url="https://example.test/paris", text="Officials reopened the Paris bridge after flood repairs.",
            published_at="2026-10-21", collected_at="2026-11-03", source_type="news",
        ),
    ]
    claim = Claim(
        claim_id="v_s001_c001", segment_id="v_s001", start=1, end=4,
        text="Officials reopened the Paris bridge after flood repairs", sources=[ClaimSource(
            source_id="v_s001_speech_001", modality="speech", start=1, end=4,
            text="Officials reopened the Paris bridge after flood repairs",
        )],
    )
    index = LocalEvidenceIndex(documents)
    try:
        result = run_retrieval("v", ClaimResult(video_id="v", claims=[claim]), index,
                               RetrievalConfig(top_k=2))
    finally:
        index.close()

    found = result.claims[0].evidence
    assert [item.doc_id for item in found] == ["doc-paris"]
    assert found[0].publisher == "Wire Service"
    assert found[0].url == "https://example.test/paris"
    assert found[0].published_at == "2026-10-21"
    assert "Paris bridge" in found[0].excerpt
    assert found[0].rank == 1


def test_retrieval_indexes_chinese_text():
    index = LocalEvidenceIndex([
        EvidenceDocument(doc_id="cq", title="重庆新闻", text="警方宣布重庆大桥重新开放"),
        EvidenceDocument(doc_id="sh", title="上海新闻", text="警方宣布上海大桥重新开放"),
    ])
    try:
        found = index.search("重庆大桥重新开放", top_k=2, max_query_chars=1000)
    finally:
        index.close()

    assert found[0].doc_id == "cq"


def test_corpus_change_invalidates_retrieval_stage(tmp_path):
    corpus = tmp_path / "documents.jsonl"
    corpus.write_text('{"doc_id":"a","text":"first version"}\n', encoding="utf-8")
    cfg = Config()
    cfg.retrieval.corpus_path = str(corpus)
    first = stage_hash("retrieval", cfg, "video-source")

    corpus.write_text('{"doc_id":"a","text":"second version"}\n', encoding="utf-8")
    second = stage_hash("retrieval", cfg, "video-source")

    assert first != second


def test_corpus_loader_rejects_duplicate_document_ids(tmp_path):
    corpus = tmp_path / "documents.jsonl"
    document = '{"doc_id":"same","text":"A valid evidence passage."}'
    corpus.write_text(document + "\n" + document + "\n", encoding="utf-8")

    try:
        load_corpus(corpus)
    except ValueError as error:
        assert "Duplicate evidence doc_id" in str(error)
    else:
        raise AssertionError("duplicate document IDs must be rejected")


def test_retrieval_stage_caches_results_and_invalidates_when_corpus_changes(tmp_path):
    corpus = tmp_path / "documents.jsonl"
    corpus.write_text(
        '{"doc_id":"source-1","title":"Bridge report","publisher":"Local News",'
        '"text":"Officials reopened the bridge after repairs."}\n', encoding="utf-8",
    )
    source = tmp_path / "video.mp4"
    source.write_bytes(b"synthetic source")
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    cfg.retrieval.corpus_path = str(corpus)
    claims = ClaimResult(video_id="video", claims=[Claim(
        claim_id="video_s001_c001", segment_id="video_s001", start=1, end=4,
        text="Officials reopened the bridge", sources=[ClaimSource(
            source_id="video_s001_speech_001", modality="speech", start=1, end=4,
            text="Officials reopened the bridge",
        )],
    )])
    cache = Cache(cfg.paths.cache_root)
    cache.put("video", "claims", claims, stage_hash("claims", cfg, source_fingerprint(source)))

    first = run_pipeline({"video": source}, cfg, ["retrieval"])
    cached = cache.get("video", "retrieval", RetrievalResult)
    again = run_pipeline({"video": source}, cfg, ["retrieval"])
    corpus.write_text(
        '{"doc_id":"source-2","title":"Updated bridge report",'
        '"text":"Officials reopened the bridge after repairs."}\n', encoding="utf-8",
    )
    refreshed = run_pipeline({"video": source}, cfg, ["retrieval"])
    updated = cache.get("video", "retrieval", RetrievalResult)

    assert first["retrieval"]["done"] == 1
    assert cached.claims[0].evidence[0].doc_id == "source-1"
    assert again["retrieval"]["skipped"] == 1
    assert refreshed["retrieval"]["done"] == 1
    assert updated.claims[0].evidence[0].doc_id == "source-2"


def test_relations_classify_and_deduplicate_syndicated_sources():
    retrieval = RetrievalResult(video_id="video", n_documents=3, claims=[ClaimRetrieval(
        claim_id="c1", query="The bridge reopened on Monday", evidence=[
            RetrievedEvidence(doc_id="a", rank=1, score=1, excerpt="The bridge reopened on Monday.",
                              source_group_id="wire-story-7"),
            RetrievedEvidence(doc_id="b", rank=2, score=0.9, excerpt="The bridge reopened on Monday.",
                              source_group_id="wire-story-7"),
            RetrievedEvidence(doc_id="c", rank=3, score=0.8, excerpt="The bridge remained closed on Monday.",
                              source_group_id="independent-local-paper"),
        ],
    )])

    class FakeClient:
        def __init__(self):
            self.outputs = iter([
                {"label": "support", "confidence": 0.9, "rationale": "Directly states it reopened."},
                {"label": "support", "confidence": 0.9, "rationale": "Syndicated copy."},
                {"label": "refute", "confidence": 0.8, "rationale": "States the bridge remained closed."},
            ])

        def complete_json(self, *args, **kwargs):
            return SimpleNamespace(parsed=next(self.outputs))

    result = classify_relations(retrieval, RelationConfig(mode="ollama"), FakeClient())
    claim = result.claims[0]

    assert [relation.label for relation in claim.relations] == ["support", "support", "refute"]
    assert claim.relations[1].duplicate_of == "a"
    assert claim.relations[1].counts_as_independent is False
    assert len(claim.independent_support_groups) == 1
    assert len(claim.independent_refute_groups) == 1


def test_disabled_relation_classifier_returns_unknown_without_claiming_support():
    retrieval = RetrievalResult(video_id="video", n_documents=1, claims=[ClaimRetrieval(
        claim_id="c1", query="A claim", evidence=[
            RetrievedEvidence(doc_id="a", rank=1, score=1, excerpt="Related passage", source_group_id="g")
        ],
    )])

    result = classify_relations(retrieval, RelationConfig(mode="none"), client=None)

    assert result.claims[0].relations[0].label == "unknown"
    assert result.claims[0].independent_support_groups == []


def test_evaluation_splits_are_deterministic_and_keep_duplicate_sources_together():
    samples = [EvaluationSample(
        video_id=f"v{i}", path=f"v{i}.mp4", sha256=f"hash-{i // 2}", duration_s=10,
    ) for i in range(12)]

    first = assign_grouped_splits(samples, seed=4)
    second = assign_grouped_splits(samples, seed=4)

    assert [sample.split for sample in first] == [sample.split for sample in second]
    for left, right in zip(first[::2], first[1::2]):
        assert left.split == right.split
    validate_split_isolation(first)


def test_evaluation_split_validator_rejects_source_group_leakage():
    samples = [
        EvaluationSample(video_id="a", path="a.mp4", sha256="a", duration_s=10,
                         source_group_id="same-origin", split="dev"),
        EvaluationSample(video_id="b", path="b.mp4", sha256="b", duration_s=10,
                         source_group_id="same-origin", split="test"),
    ]

    try:
        validate_split_isolation(samples)
    except ValueError as error:
        assert "Source groups cross dataset splits" in str(error)
    else:
        raise AssertionError("source leakage must be rejected")


def test_evaluation_annotation_rejects_spans_beyond_duration():
    try:
        EvaluationSample(
            video_id="v", path="v.mp4", sha256="hash", duration_s=10,
            label="manipulated", annotation_status="adjudicated",
            annotation_source="two-reviewer-consensus",
            manipulated_spans=[{"start": 8, "end": 11}],
        )
    except ValueError as error:
        assert "exceeds video duration" in str(error)
    else:
        raise AssertionError("out-of-range annotation spans must be rejected")


def test_adjudication_preserves_conflict_and_requires_independent_sources():
    relations = RelationResult(video_id="v", model="test", claims=[
        ClaimRelations(claim_id="conflict", relations=[
            EvidenceRelation(claim_id="conflict", doc_id="s1", label="support", confidence=0.9,
                             source_group_id="group:s1", counts_as_independent=True),
            EvidenceRelation(claim_id="conflict", doc_id="r1", label="refute", confidence=0.8,
                             source_group_id="group:r1", counts_as_independent=True),
        ]),
        ClaimRelations(claim_id="copies", relations=[
            EvidenceRelation(claim_id="copies", doc_id="copy1", label="support", confidence=0.95,
                             source_group_id="group:wire", counts_as_independent=True),
            EvidenceRelation(claim_id="copies", doc_id="copy2", label="support", confidence=0.95,
                             source_group_id="group:wire", duplicate_of="copy1"),
        ]),
    ])

    result = adjudicate_claim_relations(relations, AdjudicationConfig(
        min_support_groups=2, min_refute_groups=2,
    ))

    assert result.claims[0].decision == "insufficient"  # one source per side is not enough
    assert result.claims[1].decision == "insufficient"  # syndicated copies are one group
    assert result.claims[0].raw_truth_score > 0.5


def test_adjudication_marks_conflicting_independent_evidence():
    relations = RelationResult(video_id="v", model="test", claims=[
        ClaimRelations(claim_id="c", relations=[
            EvidenceRelation(claim_id="c", doc_id="s1", label="support", confidence=0.9,
                             source_group_id="group:s1", counts_as_independent=True),
            EvidenceRelation(claim_id="c", doc_id="s2", label="support", confidence=0.85,
                             source_group_id="group:s2", counts_as_independent=True),
            EvidenceRelation(claim_id="c", doc_id="r1", label="refute", confidence=0.9,
                             source_group_id="group:r1", counts_as_independent=True),
            EvidenceRelation(claim_id="c", doc_id="r2", label="refute", confidence=0.8,
                             source_group_id="group:r2", counts_as_independent=True),
        ]),
    ])

    decision = adjudicate_claim_relations(relations, AdjudicationConfig()).claims[0]

    assert decision.decision == "conflicted"
    assert len(decision.supporting_groups) == len(decision.refuting_groups) == 2


def test_retrieval_relations_adjudication_pipeline_chain(tmp_path):
    corpus = tmp_path / "documents.jsonl"
    corpus.write_text(
        '{"doc_id":"source-1","text":"Officials reopened the bridge after repairs."}\n',
        encoding="utf-8",
    )
    source = tmp_path / "video.mp4"
    source.write_bytes(b"source video fixture")
    cfg = Config()
    cfg.paths.cache_root = str(tmp_path / "cache")
    cfg.retrieval.corpus_path = str(corpus)
    cfg.relation.mode = "none"
    claims = ClaimResult(video_id="video", claims=[Claim(
        claim_id="video_s001_c001", segment_id="video_s001", start=0, end=5,
        text="Officials reopened the bridge", sources=[ClaimSource(
            source_id="speech-1", modality="speech", start=0, end=5,
            text="Officials reopened the bridge",
        )],
    )])
    cache = Cache(cfg.paths.cache_root)
    cache.put("video", "claims", claims, stage_hash("claims", cfg, source_fingerprint(source)))

    summary = run_pipeline({"video": source}, cfg, ["retrieval", "relations", "adjudication"])
    adjudication = cache.get("video", "adjudication", AdjudicationResult)

    assert all(stage["done"] == 1 and stage["failed"] == 0 for stage in summary.values())
    assert adjudication.claims[0].decision == "insufficient"
    assert adjudication.claims[0].raw_truth_score == 0.5
