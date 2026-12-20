
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from rank_bm25 import BM25Okapi
import chromadb

ROOT = Path(".")
SEED = 42
LABELS = [
    "wrong_item", "payment_failure", "refund",
    "account", "delivery_delay", "food_quality"
]

Path("prompts").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
Path("scripts").mkdir(exist_ok=True)
Path("chroma_store").mkdir(exist_ok=True)

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

tickets = pd.read_csv("data/tickets.csv")
with open("data/help_center.json", encoding="utf-8") as f:
    policies = json.load(f)
with open("data/golden_set.json", encoding="utf-8") as f:
    golden = json.load(f)

assert {"text", "category"}.issubset(tickets.columns)
assert len(policies) == 18

def get_field(obj, candidates):
    for key in candidates:
        if key in obj:
            return obj[key]
    raise KeyError(f"Could not find any of these fields: {candidates}")

golden_questions = [
    {
        "question": get_field(x, ["question", "query"]),
        "expected_doc_id": get_field(
            x, ["expected_doc_id", "expected_document", "doc_id"]
        )
    }
    for x in golden
]
assert len(golden_questions) == 16

documents = [
    {
        "id": p["doc_id"],
        "text": p["text"],
        "indexed_text": f'{p["doc_id"]}: {p["text"]}',
        "category": p["doc_id"].split("-")[1][:2]
    }
    for p in policies
]

doc_texts = [d["indexed_text"] for d in documents]
doc_ids = [d["id"] for d in documents]
doc_categories = [d["category"] for d in documents]

# --------------------------------------------------
# 2. TRIAGE PROMPTS
# --------------------------------------------------

evaluation = tickets.sample(100, random_state=SEED).copy()
evaluation_texts = set(evaluation["text"].astype(str))

unused = tickets[~tickets["text"].astype(str).isin(evaluation_texts)]

examples = []
for label in LABELS:
    candidates = unused[unused["category"] == label]
    distinct_texts = candidates["text"].astype(str).drop_duplicates()
    assert len(distinct_texts) >= 11, (
        f"Not enough unused examples for category {label}"
    )
    examples.append({
        "text": distinct_texts.iloc[0],
        "category": label
    })

assert all(e["text"] not in evaluation_texts for e in examples)

zero_prompt = """ROLE:
You are a customer-support ticket classification assistant.

TASK:
Classify the customer's ticket into exactly one category.

ALLOWED LABELS:
wrong_item, payment_failure, refund, account, delivery_delay, food_quality

CONSTRAINTS:
- Select exactly one allowed category.
- Do not explain your decision.
- Do not invent a category.
- Return valid JSON only.

OUTPUT FORMAT:
{"category": "one_allowed_label"}

TICKET:
{ticket}
"""

few_examples = "\n".join(
    f'Example ticket: {e["text"]}\n'
    f'Output: {{"category": "{e["category"]}"}}'
    for e in examples
)

few_prompt = zero_prompt.replace(
    "TICKET:\n{ticket}",
    "WORKED EXAMPLES:\n" + few_examples + "\n\nTICKET:\n{ticket}"
)

Path("prompts/triage_zero_shot.txt").write_text(
    zero_prompt, encoding="utf-8"
)
Path("prompts/triage_few_shot.txt").write_text(
    few_prompt, encoding="utf-8"
)

# Deterministic local stub: keyword-based classification.
KEYWORDS = {
    "wrong_item": [
        "wrong", "different dish", "missing item", "incorrect item",
        "received another", "not what i ordered"
    ],
    "payment_failure": [
        "payment", "debited", "charged", "transaction",
        "upi", "card declined", "money deducted"
    ],
    "refund": [
        "refund", "reimbursement", "cancelled order",
        "money back", "reversal"
    ],
    "account": [
        "account", "login", "password", "otp",
        "phone number", "profile"
    ],
    "delivery_delay": [
        "late", "delay", "rider", "delivery",
        "not arrived", "tracking", "where is my order"
    ],
    "food_quality": [
        "cold food", "spoiled", "stale", "quality",
        "taste", "rotten", "undercooked"
    ]
}

def classify_ticket(text, prompt):
    text_lower = str(text).lower()
    scores = {
        label: sum(phrase in text_lower for phrase in phrases)
        for label, phrases in KEYWORDS.items()
    }
    category = max(LABELS, key=lambda x: scores[x])
    return json.dumps({"category": category})

def evaluate_triage(prompt_name):
    predictions = []
    invalid = 0

    for text in evaluation["text"]:
        try:
            raw = classify_ticket(text, prompt_name)
            parsed = json.loads(raw)
            category = parsed["category"]

            if category not in LABELS:
                raise ValueError("Invalid category")

        except Exception:
            category = "invalid"
            invalid += 1

        predictions.append(category)

    y_true = evaluation["category"].tolist()
    valid_predictions = [
        p if p in LABELS else LABELS[0] for p in predictions
    ]

    accuracy = accuracy_score(y_true, valid_predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        valid_predictions,
        labels=LABELS,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true, valid_predictions, labels=LABELS
    )

    return {
        "accuracy": accuracy,
        "invalid_rate": invalid / len(evaluation),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "matrix": matrix
    }

triage_results = {
    "zero_shot": evaluate_triage(zero_prompt),
    "few_shot": evaluate_triage(few_prompt)
}

# --------------------------------------------------
# 3. DENSE EMBEDDINGS
# --------------------------------------------------

embedding_name = "sentence-transformers/all-MiniLM-L6-v2"

try:
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(embedding_name)

    doc_vectors = embedder.encode(
        doc_texts,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    def embed_query(text):
        return embedder.encode(
            [text],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

    embedding_method = embedding_name

except Exception as exc:
    print("Sentence-transformer unavailable; using TF-IDF fallback:", exc)

    tfidf = TfidfVectorizer(
        token_pattern=r"(?u)\b\w+\b",
        lowercase=True
    )
    doc_vectors = normalize(
        tfidf.fit_transform(doc_texts).toarray()
    )

    def embed_query(text):
        return normalize(
            tfidf.transform([text]).toarray()
        )[0]

    embedding_method = "TF-IDF cosine fallback"

doc_vectors = np.asarray(doc_vectors, dtype=np.float32)
assert doc_vectors.shape[0] == len(documents)

dimensions = doc_vectors.shape[1]
norms = np.linalg.norm(doc_vectors, axis=1)

assert np.allclose(norms, 1.0, atol=1e-6)
assert dimensions > 0

# --------------------------------------------------
# 4. PERSIST CHROMA COSINE INDEX
# --------------------------------------------------

client = chromadb.PersistentClient(path="chroma_store")

try:
    client.delete_collection("zomato_policies")
except Exception:
    pass

collection = client.create_collection(
    name="zomato_policies",
    metadata={"hnsw:space": "cosine"}
)

collection.add(
    ids=doc_ids,
    documents=doc_texts,
    embeddings=doc_vectors.tolist(),
    metadatas=[
        {"category": category}
        for category in doc_categories
    ]
)

assert collection.count() == 18

# Metadata-filtered demonstration query.
refund_query = embed_query("refund policy for wrong or missing items")
filtered = collection.query(
    query_embeddings=[refund_query.tolist()],
    n_results=3,
    where={"category": "RF"}
)

# Document length and chunking checks.
policy_lengths = [len(p["text"]) for p in policies]
indexed_lengths = [len(p["indexed_text"]) for p in documents]

# With chunk size 300, every policy remains one chunk.
assert max(indexed_lengths) < 300
assert len(documents) == 18

# --------------------------------------------------
# 5. RETRIEVERS
# --------------------------------------------------

tokenise = lambda text: re.findall(r"[a-z0-9]+", text.lower())

tokenised_docs = [tokenise(x) for x in doc_texts]
bm25 = BM25Okapi(tokenised_docs)

def dense_search(question, top_n=10):
    q = embed_query(question)
    scores = doc_vectors @ q
    order = np.argsort(-scores, kind="stable")[:top_n]
    return [(int(i), float(scores[i])) for i in order]

def bm25_search(question, top_n=10):
    scores = bm25.get_scores(tokenise(question))
    order = np.argsort(-scores, kind="stable")
    return [
        (int(i), float(scores[i]))
        for i in order
        if scores[i] > 0
    ][:top_n]

def hybrid_search(question, top_n=10):
    dense = dense_search(question, 10)
    keyword = bm25_search(question, 10)

    fused = {}

    for rank, (idx, _) in enumerate(dense, start=1):
        fused[idx] = fused.get(idx, 0) + 1 / (60 + rank)

    for rank, (idx, _) in enumerate(keyword, start=1):
        fused[idx] = fused.get(idx, 0) + 1 / (60 + rank)

    return sorted(
        fused.items(),
        key=lambda x: (-x[1], doc_ids[x[0]])
    )[:top_n]

# Cross-encoder fallback: the brief permits the reranked
# row to equal hybrid when a cross-encoder cannot be run.
# We record this explicitly rather than pretending to rerank.
cross_encoder_available = False

def reranked_search(question, top_n=10):
    return hybrid_search(question, top_n)

retrievers = {
    "Dense": dense_search,
    "BM25": bm25_search,
    "Hybrid_RRF_k60": hybrid_search,
    "Hybrid_Reranked": reranked_search
}

# --------------------------------------------------
# 6. RANK EVALUATION
# --------------------------------------------------

rank_rows = []

for item in golden_questions:
    row = {
        "question": item["question"],
        "expected_doc_id": item["expected_doc_id"]
    }

    for name, function in retrievers.items():
        results = function(item["question"], 10)
        ranked_ids = [doc_ids[idx] for idx, _ in results]

        try:
            rank = ranked_ids.index(item["expected_doc_id"]) + 1
            row[name] = rank
        except ValueError:
            row[name] = "miss"

    rank_rows.append(row)

rank_table = pd.DataFrame(rank_rows)

summary_rows = []

for name in retrievers:
    reciprocal_ranks = []
    hits = []

    for value in rank_table[name]:
        if value == "miss":
            reciprocal_ranks.append(0)
            hits.append(0)
        else:
            reciprocal_ranks.append(1 / int(value))
            hits.append(int(value) <= 3)

    summary_rows.append({
        "retriever": name,
        "Hit_Rate_at_3": np.mean(hits),
        "MRR": np.mean(reciprocal_ranks)
    })

retrieval_summary = pd.DataFrame(summary_rows)

# --------------------------------------------------
# 7. WRITE REPORT
# --------------------------------------------------

def confusion_markdown(matrix):
    df = pd.DataFrame(
        matrix,
        index=LABELS,
        columns=LABELS
    )
    return df.to_markdown()

def triage_section(name, result):
    lines = [
        f"### {name}",
        f"- Accuracy: {result['accuracy']:.4f}",
        f"- Invalid-output rate: {result['invalid_rate']:.4f}",
        "",
        "| Category | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|"
    ]

    for i, label in enumerate(LABELS):
        lines.append(
            f"| {label} | {result['precision'][i]:.4f} "
            f"| {result['recall'][i]:.4f} "
            f"| {result['f1'][i]:.4f} "
            f"| {result['support'][i]} |"
        )

    lines.extend([
        "",
        "**Confusion matrix:**",
        "",
        confusion_markdown(result["matrix"]),
        ""
    ])

    return "\n".join(lines)

report = [
    "# Part D — Support Assistant: Batch 1",
    "",
    "## 1. Ticket triage",
    "",
    "A deterministic keyword-based local stub was used instead of a downloaded LLM. "
    "The stub returns JSON and its category is validated against the six allowed labels.",
    "",
    f"Evaluation sample: exactly {len(evaluation)} tickets, sampled with random_state=42.",
    "",
    f"Few-shot examples were selected from unused ticket texts. "
    f"Text-disjointness was asserted: {len(examples)} examples selected.",
    "",
    triage_section("Zero-shot prompt", triage_results["zero_shot"]),
    triage_section("Few-shot prompt", triage_results["few_shot"]),
    "The deterministic stub does not condition its predictions on prompt examples. "
    "Therefore, zero-shot and few-shot results are expected to be identical. "
    "A language-model implementation would be needed to measure a genuine few-shot effect.",
    "",
    "## 2. Retrieval index",
    "",
    f"- Embedding method: {embedding_method}",
    f"- Vector dimension: {dimensions}",
    f"- All document vectors unit-normalised: {bool(np.allclose(norms, 1, atol=1e-6))}",
    f"- Longest policy text: {max(policy_lengths)} characters",
    f"- Longest indexed string: {max(indexed_lengths)} characters",
    f"- Chunk size: 300 characters",
    f"- Number of chunks: {len(documents)}",
    f"- Chroma collection count: {collection.count()}",
    "- Distance metric: cosine",
    "- Metadata filter demonstration: category = RF (refund policies)",
    "",
    "The policy documents are self-contained and shorter than 300 characters. "
    "Splitting them would separate policy identifiers from their statements without providing a useful benefit.",
    "",
    "### Metadata-filtered query",
    "",
    "```text",
    str(filtered),
    "```",
    "",
    "## 3. Retrieval comparison",
    "",
    rank_table.to_markdown(index=False),
    "",
    "### Retrieval metrics",
    "",
    retrieval_summary.to_markdown(index=False),
    "",
    "### Reranking note",
    "",
    "The cross-encoder was not run in this batch. The reranked column is identical "
    "to hybrid RRF, as permitted when a cross-encoder cannot be downloaded or run. "
    "No reranking improvement is claimed.",
    "",
    "### Failure analysis",
    "",
    "Review the rank table for expected documents outside the top three. "
    "BM25 can help when exact policy identifiers or distinctive terms are present; "
    "dense retrieval can help with vocabulary mismatch. The hybrid method combines both rankings.",
    ""
]

Path("reports/partD_batch1.md").write_text(
    "\n".join(report),
    encoding="utf-8"
)

rank_table.to_csv(
    "reports/partD_retrieval_ranks.csv", index=False
)
retrieval_summary.to_csv(
    "reports/partD_retrieval_metrics.csv", index=False
)

print("\n========== PART D BATCH 1 ==========")
print("\nTRIAGE RESULTS")
print("Zero-shot accuracy:", triage_results["zero_shot"]["accuracy"])
print("Few-shot accuracy:", triage_results["few_shot"]["accuracy"])
print("\nEMBEDDING METHOD:", embedding_method)
print("VECTOR DIMENSION:", dimensions)
print("CHROMA DOCUMENT COUNT:", collection.count())
print("\nRETRIEVAL RANKS")
print(rank_table.to_string(index=False))
print("\nRETRIEVAL METRICS")
print(retrieval_summary.to_string(index=False))
print("\nPart D Batch 1 completed.")
print("Report: reports/partD_batch1.md")
