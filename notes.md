## ector vs hybrid (library_guide.pdf, MIN_SCORE 0.55, RRF k=60)

| Question | Vector top (cosine) | Keyword match? | Hybrid effect |
|---|---|---|---|
| What is CampusNet? | Wi-Fi chunk 0.676 (next 0.591) | yes | same order, margin doubled (0.033 vs 0.016) |
| thesis copies | borrowing chunk 0.613 (next 0.599) | yes | confirms a shaky vector pick |
| Can I take books home? | ID/borrowing chunk 0.671 | no | synonyms: only vector can help |
| How much does colour printing cost? | printing chunk 0.671 | no | 'much' is not a stop word, AND query fails |
| What is the capital of France? | none (all < 0.55) | no | both empty, refused with 0 answer calls |

Findings:
- On a 1-document corpus vector search already ranks well; hybrid mainly widens the margin when both agree.
- Every chunk scored >= 0.55 for on-topic questions, so the cosine gate only filters off-topic ones.
- websearch_to_tsquery uses AND: one extra word ("much") kills the match. Day 11: try OR + ranking, and re-check the gate.
- Real gains need a bigger corpus and an eval set to measure recall@k, not 5 hand-picked questions.