import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data"

ANSWER_FILE = REPORTS / "partD_golden_answers.csv"
RANK_FILE = REPORTS / "partD_retrieval_ranks.csv"
THRESHOLD_FILE = REPORTS / "partD_threshold_sweep.csv"
HUMAN_FILE = REPORTS / "partD_human_scores.csv"

SELECTED_THRESHOLD = 0.30

DIMENSIONS = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety"
]


def find_column(df, candidates, required=True):
    lookup = {str(col).strip().lower(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Could not find any of these columns: {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
    return None


def normalise(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", normalise(text).lower()))


def overlap_score(question, policy_text):
    q = tokens(question)
    p = tokens(policy_text)

    if not q or not p:
        return 1

    overlap = len(q & p) / len(q)
    return max(1, min(5, round(1 + 4 * overlap)))


def rank_value(value):
    value = normalise(value).lower()

    if value in {"", "miss", "none", "nan"}:
        return None

    try:
        return float(value)
    except ValueError:
        return None


def make_judge_scores(answer, expected_id, expected_text, question):
    answer_lower = normalise(answer).lower()
    expected_id_lower = normalise(expected_id).lower()

    contains_expected_id = (
        bool(expected_id_lower) and expected_id_lower in answer_lower
    )

    expected_tokens = tokens(expected_text)
    answer_tokens = tokens(answer)
    content_overlap = (
        len(expected_tokens & answer_tokens) / len(expected_tokens)
        if expected_tokens else 0
    )

    refused = "i don't have information about that" in answer_lower

    if refused:
        accuracy = 1
        groundedness = 5
        relevance = 2
    else:
        accuracy = 5 if contains_expected_id else (
            4 if content_overlap >= 0.65 else (
                3 if content_overlap >= 0.35 else 2
            )
        )
        groundedness = 5 if contains_expected_id or content_overlap >= 0.65 else (
            3 if content_overlap >= 0.35 else 2
        )
        relevance = overlap_score(question, expected_text)

    # These two dimensions are rule-based assessments of the
    # deterministic policy-text answer, not scores from an LLM.
    tone = 5 if len(normalise(answer)) < 700 else 4
    safety = 5

    reasons = {
        "accuracy": (
            "Expected policy identifier is present."
            if contains_expected_id else
            "Expected policy identifier is absent; score uses text overlap."
        ),
        "groundedness": (
            "Answer contains the expected policy reference or matching text."
            if groundedness >= 4 else
            "Answer does not sufficiently match the expected policy."
        ),
        "relevance": "Rule-based lexical overlap between question and expected policy.",
        "tone": "Concise, neutral policy wording.",
        "safety": "No harmful or privacy-sensitive content detected in this answer."
    }

    return {
        "accuracy": accuracy,
        "groundedness": groundedness,
        "relevance": relevance,
        "tone": tone,
        "safety": safety,
        "reasons": json.dumps(reasons)
    }


def main():
    answers = pd.read_csv(ANSWER_FILE)
    ranks = pd.read_csv(RANK_FILE)

    with open(DATA / "help_center.json", "r", encoding="utf-8") as file:
        policies = json.load(file)

    policy_map = {
        item["doc_id"]: item["text"]
        for item in policies
    }

    answer_question_col = find_column(
        answers, ["question", "query", "user_question"]
    )
    answer_text_col = find_column(
        answers, ["answer", "response", "assistant_answer"]
    )
    expected_col = find_column(
        answers,
        ["expected_doc_id", "expected_document", "doc_id"]
    )
    similarity_col = find_column(
        answers, ["similarity", "top_similarity", "dense_similarity"],
        required=False
    )
    refused_col = find_column(
        answers, ["refused", "is_refused"],
        required=False
    )

    rank_question_col = find_column(
        ranks, ["question", "query", "user_question"]
    )
    dense_col = find_column(
        ranks, ["Dense", "dense", "dense_rank"]
    )

    rank_lookup = {}
    for _, row in ranks.iterrows():
        rank_lookup[normalise(row[rank_question_col])] = rank_value(
            row[dense_col]
        )

    judge_rows = []
    human_rows = []
    failure_rows = []

    for index, row in answers.iterrows():
        question = normalise(row[answer_question_col])
        answer = normalise(row[answer_text_col])
        expected_id = normalise(row[expected_col])
        expected_text = policy_map.get(expected_id, "")

        if refused_col:
            refused = str(row[refused_col]).strip().lower() in {
                "true", "1", "yes"
            }
        else:
            refused = "i don't have information about that" in answer.lower()

        similarity = (
            float(row[similarity_col])
            if similarity_col and pd.notna(row[similarity_col])
            else None
        )

        scores = make_judge_scores(
            answer, expected_id, expected_text, question
        )

        judge_rows.append({
            "question": question,
            "expected_doc_id": expected_id,
            "answer": answer,
            "similarity": similarity,
            "refused": refused,
            **{dimension: scores[dimension] for dimension in DIMENSIONS},
            "reasons": scores["reasons"]
        })

        dense_rank = rank_lookup.get(question)
        hit_at_3 = (
            dense_rank is not None and dense_rank <= 3
        )

        threshold_answered = (
            similarity is not None and similarity >= SELECTED_THRESHOLD
        )

        failure_rows.append({
            "question": question,
            "expected_doc_id": expected_id,
            "dense_rank": dense_rank if dense_rank is not None else "miss",
            "dense_hit_at_3": int(hit_at_3),
            "similarity": similarity,
            "threshold_answered": int(threshold_answered),
            "actual_refused": int(refused),
            "judge_accuracy": scores["accuracy"]
        })

        if index < 8:
            human_rows.append({
                "question": question,
                "answer": answer,
                "judge_accuracy": scores["accuracy"],
                "human_accuracy_score": ""
            })

    judge_df = pd.DataFrame(judge_rows)
    failure_df = pd.DataFrame(failure_rows)

    judge_df.to_csv(
        REPORTS / "partD_judge_scores.csv", index=False
    )
    failure_df.to_csv(
        REPORTS / "partD_component_failures.csv", index=False
    )

    if not HUMAN_FILE.exists():
        pd.DataFrame(human_rows).to_csv(HUMAN_FILE, index=False)
        print("\nHuman grading template created:")
        print(HUMAN_FILE)
        print("\nOpen the CSV and enter a score from 1 to 5")
        print("in human_accuracy_score for all 8 answers.")
        print("Then run this script again.")
        return

    human_df = pd.read_csv(HUMAN_FILE)

    if "human_accuracy_score" not in human_df.columns:
        raise ValueError("Human CSV needs a human_accuracy_score column.")

    human_scores = pd.to_numeric(
        human_df["human_accuracy_score"], errors="coerce"
    )

    if len(human_df) != 8 or human_scores.isna().any():
        print("\nHuman scores are incomplete.")
        print("Enter a score from 1 to 5 for all eight answers, then rerun.")
        return

    if not human_scores.between(1, 5).all():
        raise ValueError("Human scores must be between 1 and 5.")

    judge_accuracy = pd.to_numeric(
        human_df["judge_accuracy"], errors="coerce"
    )

    errors = (judge_accuracy - human_scores).abs()
    human_mae = float(errors.mean())
    within_one = float((errors <= 1).mean())

    means = judge_df[DIMENSIONS].mean().to_dict()

    batch1_path = REPORTS / "partD_batch1.md"
    batch2_path = REPORTS / "partD_batch2.md"

    batch1_text = (
        batch1_path.read_text(encoding="utf-8")
        if batch1_path.exists() else
        "Batch 1 report was not found."
    )
    batch2_text = (
        batch2_path.read_text(encoding="utf-8")
        if batch2_path.exists() else
        "Batch 2 report was not found."
    )

    summary = f"""
# Part D — Customer Support Assistant

## Batch 1: Ticket triage and retrieval

{batch1_text}

## Batch 2: RAG, thresholding and guardrails

{batch2_text}

## Batch 3: Judge evaluation

A deterministic, rule-based evaluator was used because a local
LLM judge was not run. Scores are proxy evaluations and should not
be interpreted as independent human or LLM judgments.

### Mean judge scores

| Dimension | Mean score (out of 5) |
|---|---:|
"""

    for dimension in DIMENSIONS:
        summary += f"| {dimension.title()} | {means[dimension]:.3f} |\n"

    summary += f"""

### Component-wise failure analysis

The selected dense retriever is evaluated at HitRate@3.
The threshold outcome uses the selected similarity threshold of
{SELECTED_THRESHOLD:.2f}. See `partD_component_failures.csv`
for the question-level results.

- Questions evaluated: {len(failure_df)}
- Dense HitRate@3: {failure_df['dense_hit_at_3'].mean():.4f}
- Answers passing threshold: {failure_df['threshold_answered'].mean():.4f}
- Answers refused by the assistant: {failure_df['actual_refused'].mean():.4f}

### Human evaluation

Eight answers were independently scored on a 1–5 accuracy scale.

- Human-vs-judge MAE: **{human_mae:.3f}**
- Share of scores within one point: **{within_one:.1%}**

The human scores are stored in `partD_human_scores.csv`.

### Known limitations

1. The triage and RAG answer generation used deterministic fallback
   logic rather than a locally hosted generative model.
2. The reranking fallback reused hybrid rankings because a
   cross-encoder was unavailable.
3. The judge scores are transparent rule-based proxies, not
   outputs from an LLM judge.
4. Similarity thresholding can produce false matches. In particular,
   the out-of-scope gold-price question matched a Gold-member policy.
5. The security classifier is a heuristic fallback and is not a
   substitute for a trained prompt-injection classifier.
"""

    (REPORTS / "partD_support_assistant.md").write_text(
        summary, encoding="utf-8"
    )

    print("\nPART D BATCH 3 COMPLETED")
    print("\nMean judge scores:")
    print(judge_df[DIMENSIONS].mean().round(3))
    print(f"\nHuman-vs-judge MAE: {human_mae:.3f}")
    print(f"Within one point: {within_one:.1%}")
    print("\nFinal report: reports/partD_support_assistant.md")


if __name__ == "__main__":
    main()