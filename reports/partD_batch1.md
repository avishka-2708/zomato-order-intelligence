# Part D — Support Assistant: Batch 1

## 1. Ticket triage

A deterministic keyword-based local stub was used instead of a downloaded LLM. The stub returns JSON and its category is validated against the six allowed labels.

Evaluation sample: exactly 100 tickets, sampled with random_state=42.

Few-shot examples were selected from unused ticket texts. Text-disjointness was asserted: 6 examples selected.

### Zero-shot prompt
- Accuracy: 0.8300
- Invalid-output rate: 0.0000

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| wrong_item | 0.5143 | 1.0000 | 0.6792 | 18 |
| payment_failure | 1.0000 | 0.6957 | 0.8205 | 23 |
| refund | 1.0000 | 1.0000 | 1.0000 | 13 |
| account | 1.0000 | 0.9231 | 0.9600 | 13 |
| delivery_delay | 1.0000 | 0.7222 | 0.8387 | 18 |
| food_quality | 1.0000 | 0.7333 | 0.8462 | 15 |

**Confusion matrix:**

|                 |   wrong_item |   payment_failure |   refund |   account |   delivery_delay |   food_quality |
|:----------------|-------------:|------------------:|---------:|----------:|-----------------:|---------------:|
| wrong_item      |           18 |                 0 |        0 |         0 |                0 |              0 |
| payment_failure |            7 |                16 |        0 |         0 |                0 |              0 |
| refund          |            0 |                 0 |       13 |         0 |                0 |              0 |
| account         |            1 |                 0 |        0 |        12 |                0 |              0 |
| delivery_delay  |            5 |                 0 |        0 |         0 |               13 |              0 |
| food_quality    |            4 |                 0 |        0 |         0 |                0 |             11 |

### Few-shot prompt
- Accuracy: 0.8300
- Invalid-output rate: 0.0000

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| wrong_item | 0.5143 | 1.0000 | 0.6792 | 18 |
| payment_failure | 1.0000 | 0.6957 | 0.8205 | 23 |
| refund | 1.0000 | 1.0000 | 1.0000 | 13 |
| account | 1.0000 | 0.9231 | 0.9600 | 13 |
| delivery_delay | 1.0000 | 0.7222 | 0.8387 | 18 |
| food_quality | 1.0000 | 0.7333 | 0.8462 | 15 |

**Confusion matrix:**

|                 |   wrong_item |   payment_failure |   refund |   account |   delivery_delay |   food_quality |
|:----------------|-------------:|------------------:|---------:|----------:|-----------------:|---------------:|
| wrong_item      |           18 |                 0 |        0 |         0 |                0 |              0 |
| payment_failure |            7 |                16 |        0 |         0 |                0 |              0 |
| refund          |            0 |                 0 |       13 |         0 |                0 |              0 |
| account         |            1 |                 0 |        0 |        12 |                0 |              0 |
| delivery_delay  |            5 |                 0 |        0 |         0 |               13 |              0 |
| food_quality    |            4 |                 0 |        0 |         0 |                0 |             11 |

The deterministic stub does not condition its predictions on prompt examples. Therefore, zero-shot and few-shot results are expected to be identical. A language-model implementation would be needed to measure a genuine few-shot effect.

## 2. Retrieval index

- Embedding method: sentence-transformers/all-MiniLM-L6-v2
- Vector dimension: 384
- All document vectors unit-normalised: True
- Longest policy text: 130 characters
- Longest indexed string: 142 characters
- Chunk size: 300 characters
- Number of chunks: 18
- Chroma collection count: 18
- Distance metric: cosine
- Metadata filter demonstration: category = RF (refund policies)

The policy documents are self-contained and shorter than 300 characters. Splitting them would separate policy identifiers from their statements without providing a useful benefit.

### Metadata-filtered query

```text
{'ids': [['ZPOL-RF-01', 'ZPOL-RF-03', 'ZPOL-RF-02']], 'embeddings': None, 'documents': [['ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.', 'ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.', 'ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.']], 'uris': None, 'included': ['metadatas', 'documents', 'distances'], 'data': None, 'metadatas': [[{'category': 'RF'}, {'category': 'RF'}, {'category': 'RF'}]], 'distances': [[0.3971140384674072, 0.5319303870201111, 0.5853584408760071]]}
```

## 3. Retrieval comparison

| question                                                                           | expected_doc_id   |   Dense | BM25   |   Hybrid_RRF_k60 |   Hybrid_Reranked |
|:-----------------------------------------------------------------------------------|:------------------|--------:|:-------|-----------------:|------------------:|
| I never received the paneer roll I paid for, can I get compensated?                | ZPOL-RF-01        |       2 | 8      |                3 |                 3 |
| How long until my cancelled order's money comes back?                              | ZPOL-RF-02        |       1 | 3      |                2 |                 2 |
| The restaurant already started cooking and I cancelled, what do I get back?        | ZPOL-RF-03        |       1 | 1      |                1 |                 1 |
| My food came 40 minutes later than promised, do I get anything?                    | ZPOL-DL-01        |       6 | 1      |                3 |                 3 |
| The delivery partner is not picking up calls                                       | ZPOL-DL-02        |       5 | miss   |                9 |                 9 |
| UPI debited my bank but there is no order in the app                               | ZPOL-PY-01        |       1 | 1      |                1 |                 1 |
| Can I pay cash for a 4,500 rupee party order?                                      | ZPOL-PY-02        |       1 | 2      |                1 |                 1 |
| I want all my personal data erased                                                 | ZPOL-AC-01        |       1 | miss   |                1 |                 1 |
| How can I change the mobile number linked to my profile?                           | ZPOL-AC-02        |       1 | 1      |                1 |                 1 |
| The dal was spoiled, until when can I complain?                                    | ZPOL-QL-01        |       1 | miss   |                8 |                 8 |
| I am allergic to peanuts, can the kitchen be told?                                 | ZPOL-QL-02        |       1 | 2      |                1 |                 1 |
| I have two coupon codes, can both be applied to one order?                         | ZPOL-PR-01        |       1 | 1      |                1 |                 1 |
| What does ZPOL-GC-04 say?                                                          | ZPOL-GC-04        |      10 | 1      |                2 |                 2 |
| Which form is used for ZF-330 disputes?                                            | ZPOL-RP-07        |       1 | 1      |                1 |                 1 |
| On which weekday do partners receive payouts?                                      | ZPOL-RP-09        |       1 | 2      |                1 |                 1 |
| Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02        |       1 | 1      |                1 |                 1 |

### Retrieval metrics

| retriever       |   Hit_Rate_at_3 |      MRR |
|:----------------|----------------:|---------:|
| Dense           |          0.8125 | 0.810417 |
| BM25            |          0.75   | 0.622396 |
| Hybrid_RRF_k60  |          0.875  | 0.743924 |
| Hybrid_Reranked |          0.875  | 0.743924 |

### Reranking note

The cross-encoder was not run in this batch. The reranked column is identical to hybrid RRF, as permitted when a cross-encoder cannot be downloaded or run. No reranking improvement is claimed.

### Failure analysis

Review the rank table for expected documents outside the top three. BM25 can help when exact policy identifiers or distinctive terms are present; dense retrieval can help with vocabulary mismatch. The hybrid method combines both rankings.
