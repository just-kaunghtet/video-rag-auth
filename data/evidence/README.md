# Local evidence corpus

Place one JSON object per line in `documents.jsonl`. The project does not fetch or
archive outside sources. Populate this file only with evidence you are authorized
to use.

Each document requires a stable `doc_id` and non-empty `text`. Retrieval preserves
the optional `title`, `url`, `publisher`, `published_at`, `collected_at`,
`source_type`, `language` and `license_note` values with each result.

```json
{"doc_id":"source-001","text":"Evidence passage.","title":"Article title","url":"https://example.org/article","publisher":"Publisher","published_at":"2026-11-01","collected_at":"2026-11-02","source_type":"news","language":"en","license_note":"Permitted excerpt","source_group_id":"publisher-story-001"}
```

Run `claims` and `retrieval` after their prerequisites are current, then inspect
matches with `vidauth evidence --id <video_id>`. The next stages are `relations`
and `adjudication`. Relation classification is disabled by default, so results are
`unknown` until `relation.mode` is set to `ollama` and the configured model is available.
Adjudication counts support or refutation only when source groups are explicitly
curated and its minimum independent-source threshold is met.

FTS5 ranking is a lexical retrieval baseline. Its rank and score do not indicate
whether a source supports or refutes a claim. An empty corpus produces empty retrieval
results, not a negative factual judgment.
