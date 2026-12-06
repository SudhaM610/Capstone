"""Ticket, policy-retrieval, and retention-brief workflows for the capstone."""

import argparse
import json
import re
from enum import Enum
from pathlib import Path
from typing import Literal

import chromadb
import numpy as np
import pandas as pd
from chromadb.api.types import EmbeddingFunction
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.feature_extraction.text import HashingVectorizer

from llm_client import LLMConfig, call_llm


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
POLICIES = ROOT / "data" / "policies"
REPORTS = ROOT / "reports"
CHROMA_PATH = ROOT / "data" / "chroma_policy"
FALLBACK_ANSWER = (
    "I couldn’t find an answer to that in the available Tata Play policies. "
    "Please contact customer support for confirmation."
)
RELEVANCE_THRESHOLD = 0.08
GENERIC_POLICY_QUERY_TERMS = set(ENGLISH_STOP_WORDS).union(
    {
        "company", "customer", "customers", "does", "happens", "need", "offer",
        "offers", "right", "take", "want", "way", "get", "first", "long", "did",
    }
)
POLICY_QUERY_ALIASES = {
    "automatic", "away", "back", "breaking", "cancel", "cancellation", "cash",
    "cheaper", "closing", "deducted", "engineer", "extra", "fee", "freezing",
    "home", "keep", "keeps", "leave", "likely", "mistake", "money", "moved",
    "paid", "picture", "returned", "sending", "shop", "soon", "switch", "term",
    "topped", "top", "two", "up", "wrong", "years", "year",
}


class TicketCategory(str, Enum):
    BILLING = "billing"
    SIGNAL = "signal"
    PLAN_CHANGE = "plan_change"
    CANCELLATION = "cancellation"


class ClassificationLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str
    category: TicketCategory


class ClassificationBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classifications: list[ClassificationLabel]


class TicketExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    category: TicketCategory
    subscriber_id: str | None
    urgency: Literal["low", "medium", "high"]
    issue_summary: str = Field(min_length=5, max_length=280)
    requested_action: str = Field(min_length=2, max_length=280)
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("subscriber_id")
    @classmethod
    def validate_subscriber_id(cls, value):
        if value is not None and not re.fullmatch(r"TP\d{5}", value):
            raise ValueError("subscriber_id must match TP followed by five digits")
        return value


class RetentionBrief(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    subscriber_id: str
    priority_rank: int = Field(ge=1, le=15)
    risk_probability: float = Field(ge=0.0, le=1.0)
    monthly_recharge_inr: float = Field(gt=0)
    monthly_revenue_at_risk_inr: float = Field(ge=0)
    tenure_months: int = Field(ge=0)
    failed_recharges_last_six_months: int = Field(ge=0)
    recommendation: Literal[
        "auto_renew_setup_and_grace",
        "loyalty_discount_15_percent_three_cycles",
        "free_add_on_two_months",
        "monitor_and_confirm",
    ]
    rationale: str = Field(min_length=10, max_length=400)
    checks_before_offer: list[str] = Field(min_length=1)


class LocalHashEmbeddingFunction(EmbeddingFunction[list[str]]):
    """Deterministic local text vectors; requires no model download."""

    def __init__(self, n_features: int = 512):
        self.n_features = n_features
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            stop_words="english",
        )

    @staticmethod
    def name() -> str:
        return "capstone-local-hashing-vectorizer-v1"

    @staticmethod
    def build_from_config(config: dict):
        return LocalHashEmbeddingFunction(n_features=config["n_features"])

    def get_config(self) -> dict:
        return {"n_features": self.n_features}

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self.vectorizer.transform(input).toarray().astype(np.float32).tolist()


def policy_query_is_in_scope(question: str) -> bool:
    policy_text = " ".join(
        path.read_text(encoding="utf-8").lower() for path in POLICIES.glob("*.txt")
    )
    vocabulary = set(re.findall(r"[a-z0-9]+", policy_text))
    terms = re.findall(r"[a-z0-9]+", question.lower())
    unmatched = [
        term
        for term in terms
        if len(term) > 2
        and term not in GENERIC_POLICY_QUERY_TERMS
        and term not in vocabulary
        and term not in POLICY_QUERY_ALIASES
    ]
    return not unmatched


def _strip_json_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def parse_ticket_extraction(text: str) -> TicketExtraction:
    return TicketExtraction.model_validate_json(_strip_json_fence(text))


def readable_tickets() -> pd.DataFrame:
    tickets = pd.read_csv(RAW / "tickets.csv").fillna({"text": ""})
    tickets["text"] = tickets["text"].astype(str).str.strip()
    readable = tickets.loc[tickets["text"].ne("") & tickets["text"].ne("...")].copy()
    if len(readable) != 146:
        raise ValueError(f"Expected 146 readable tickets, found {len(readable)}")
    return readable


def load_few_shot_examples() -> list[tuple[str, str]]:
    examples = pd.read_csv(RAW / "few_shot_examples.csv")
    return [(row.text, row.label) for row in examples.itertuples(index=False)]


def classify_tickets(config: LLMConfig) -> None:
    tickets = readable_tickets()
    ticket_payload = [
        {"ticket_id": row.ticket_id, "text": row.text}
        for row in tickets.itertuples(index=False)
    ]
    examples = load_few_shot_examples()
    prompt_specs = {
        "zero_shot": (
            "Classify each customer-support ticket into exactly one category: billing, "
            "signal, plan_change, cancellation. Choose the customer's primary request, "
            "not a secondary topic. Return only JSON matching the requested schema."
        ),
        "few_shot": (
            "Classify each ticket into billing, signal, plan_change, or cancellation. "
            "Use the examples to calibrate labels, choose the primary request, and return "
            "only JSON matching the requested schema.\nExamples:\n"
            + "\n".join(f"- {category}: {text}" for text, category in examples)
        ),
        "decision_rules": (
            "Assign exactly one primary intent: billing for payment/recharge/refunds; "
            "signal for picture, box, or reception faults; plan_change for upgrade, "
            "downgrade, or add-on requests; cancellation for explicit closure requests. "
            "When two topics appear, classify the requested action, not the incidental "
            "complaint. Do not infer an action the customer did not request. Return only "
            "JSON matching the requested schema."
        ),
    }
    results = tickets[["ticket_id", "subscriber_id", "text", "true_category"]].copy()
    schema = ClassificationBatch.model_json_schema()
    for prompt_name, instructions in prompt_specs.items():
        response = call_llm(
            [
                {"role": "system", "content": instructions},
                {
                    "role": "user",
                    "content": (
                        f"Return an object matching this JSON schema:\n{json.dumps(schema)}\n"
                        f"Classify these tickets:\n{json.dumps(ticket_payload, ensure_ascii=False)}"
                    ),
                },
            ],
            config=config,
            json_mode=True,
        )
        batch = ClassificationBatch.model_validate_json(_strip_json_fence(response))
        labels = {item.ticket_id: item.category.value for item in batch.classifications}
        expected_ids = set(tickets["ticket_id"])
        if len(labels) != len(batch.classifications) or set(labels) != expected_ids:
            missing = sorted(expected_ids - set(labels))
            extra = sorted(set(labels) - expected_ids)
            raise ValueError(
                f"{prompt_name} classifier returned duplicate/missing/extra IDs; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        results[f"{prompt_name}_prediction"] = results["ticket_id"].map(labels)

    results.to_csv(REPORTS / "ticket_classifications.csv", index=False)
    metric_rows = []
    for prompt_name in prompt_specs:
        predictions = results[f"{prompt_name}_prediction"]
        accuracy = float(predictions.eq(results["true_category"]).mean())
        metric_rows.append(
            {
                "prompt": prompt_name,
                "tickets": len(results),
                "accuracy": accuracy,
                "correct": int(predictions.eq(results["true_category"]).sum()),
            }
        )
    pd.DataFrame(metric_rows).to_csv(
        REPORTS / "ticket_classification_metrics.csv", index=False
    )


def extract_ticket(ticket: pd.Series, config: LLMConfig) -> dict:
    schema = TicketExtraction.model_json_schema()
    base_messages = [
        {
            "role": "system",
            "content": (
                "Extract only facts explicitly stated in the support ticket. "
                "Do not invent a subscriber ID; use null if none is present. "
                "Return a JSON object matching the supplied schema."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Schema:\n{json.dumps(schema)}\n"
                f"Ticket ID: {ticket['ticket_id']}\n"
                f"Known subscriber ID from the ticket table: {ticket['subscriber_id']}\n"
                f"Ticket text: {ticket['text']}"
            ),
        },
    ]
    messages = list(base_messages)
    last_error = ""
    for attempt in range(3):
        response = call_llm(messages, config=config, json_mode=True)
        try:
            extraction = parse_ticket_extraction(response)
            return {
                "ticket_id": ticket["ticket_id"],
                "manual_review": False,
                "attempts": attempt + 1,
                "validation_error": "",
                **extraction.model_dump(mode="json"),
            }
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            if attempt == 2:
                break
            messages.extend(
                [
                    {"role": "assistant", "content": response},
                    {
                        "role": "user",
                        "content": (
                            "The previous response failed schema validation. Fix only the "
                            "validation issues below and return valid JSON. Do not add facts.\n"
                            f"{last_error}"
                        ),
                    },
                ]
            )
    return {
        "ticket_id": ticket["ticket_id"],
        "subscriber_id": ticket["subscriber_id"] or None,
        "manual_review": True,
        "attempts": 3,
        "validation_error": last_error,
    }


def extract_all_tickets(config: LLMConfig) -> None:
    tickets = readable_tickets()
    extracted = [extract_ticket(row, config) for _, row in tickets.iterrows()]
    pd.DataFrame(extracted).to_csv(REPORTS / "ticket_extractions.csv", index=False)


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def build_policy_collection(client, chunk_size: int, overlap: int):
    name = f"policy_chunks_{chunk_size}"
    existing = {collection.name for collection in client.list_collections()}
    if name in existing:
        client.delete_collection(name)
    collection = client.create_collection(
        name=name,
        embedding_function=LocalHashEmbeddingFunction(),
        metadata={"hnsw:space": "cosine"},
    )
    ids, documents, metadatas = [], [], []
    for path in sorted(POLICIES.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        for index, chunk in enumerate(chunk_text(text, chunk_size, overlap)):
            ids.append(f"{path.stem}-{index:03d}")
            documents.append(chunk)
            metadatas.append(
                {"source": path.name, "chunk_index": index, "chunk_size": chunk_size}
            )
    if not documents:
        raise ValueError(f"No policy documents found in {POLICIES}")
    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    return collection


def retrieve_policy(collection, question: str, n_results: int = 5) -> dict:
    count = collection.count()
    if count == 0:
        return {"documents": [], "metadatas": [], "distances": [], "max_similarity": 0.0}
    result = collection.query(
        query_texts=[question],
        n_results=min(n_results, count),
        include=["documents", "metadatas", "distances"],
    )
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    similarity = max((1.0 - distance for distance in distances), default=0.0)
    return {
        "documents": documents,
        "metadatas": metadatas,
        "distances": distances,
        "max_similarity": similarity,
    }


def compare_policy_chunk_sizes(client) -> int:
    evaluation = pd.read_csv(RAW / "policy_eval.csv").fillna("")
    comparison_rows = []
    summary_rows = []
    chunk_sizes = (200, 400)
    best_chunk_size = None
    best_key = None

    for chunk_size in chunk_sizes:
        collection = build_policy_collection(client, chunk_size, overlap=40 if chunk_size == 200 else 80)
        for row in evaluation.itertuples(index=False):
            retrieved = retrieve_policy(collection, row.question)
            context = "\n".join(retrieved["documents"]).casefold()
            sources = {item["source"] for item in retrieved["metadatas"]}
            supported = bool(row.expected_file)
            source_hit = bool(supported and row.expected_file in sources)
            fact_hit = bool(
                supported
                and row.expected_fact
                and row.expected_fact.casefold() in context
            )
            in_scope = policy_query_is_in_scope(row.question)
            comparison_rows.append(
                {
                    "chunk_size": chunk_size,
                    "question": row.question,
                    "expected_file": row.expected_file,
                    "expected_fact": row.expected_fact,
                    "top_similarity": retrieved["max_similarity"],
                    "retrieved_sources": ";".join(sorted(sources)),
                    "source_hit": source_hit,
                    "expected_fact_retrieved": fact_hit,
                    "fallback_triggered": (
                        retrieved["max_similarity"] < RELEVANCE_THRESHOLD
                        or not in_scope
                    ),
                    "query_in_scope": in_scope,
                }
            )

        supported_rows = [
            item
            for item in comparison_rows
            if item["chunk_size"] == chunk_size and item["expected_file"]
        ]
        unknown_rows = [
            item
            for item in comparison_rows
            if item["chunk_size"] == chunk_size and not item["expected_file"]
        ]
        summary = {
            "chunk_size": chunk_size,
            "chunks": collection.count(),
            "supported_questions": len(supported_rows),
            "policy_file_hit_rate": np.mean([item["source_hit"] for item in supported_rows]),
            "expected_fact_hit_rate": np.mean(
                [item["expected_fact_retrieved"] for item in supported_rows]
            ),
            "supported_fallback_rate": np.mean(
                [item["fallback_triggered"] for item in supported_rows]
            ),
            "unsupported_questions": len(unknown_rows),
            "unsupported_fallback_rate": np.mean(
                [item["fallback_triggered"] for item in unknown_rows]
            ),
        }
        summary_rows.append(summary)
        key = (
            summary["expected_fact_hit_rate"],
            summary["policy_file_hit_rate"],
            summary["unsupported_fallback_rate"],
            -chunk_size,
        )
        if best_key is None or key > best_key:
            best_key = key
            best_chunk_size = chunk_size

    detail_rows = [
        row for row in comparison_rows if "question" in row
    ]
    pd.DataFrame(detail_rows).to_csv(
        REPORTS / "policy_chunk_comparison_details.csv", index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        REPORTS / "policy_chunk_comparison.csv", index=False
    )
    return int(best_chunk_size)


def answer_policy_question(
    question: str,
    collection,
    config: LLMConfig,
) -> dict:
    retrieved = retrieve_policy(collection, question)
    if (
        not retrieved["documents"]
        or retrieved["max_similarity"] < RELEVANCE_THRESHOLD
        or not policy_query_is_in_scope(question)
    ):
        return {
            "question": question,
            "answer": FALLBACK_ANSWER,
            "fallback": True,
            "sources": "",
            "top_similarity": retrieved["max_similarity"],
        }
    context = "\n\n".join(
        f"Source: {metadata['source']}\n{document}"
        for metadata, document in zip(
            retrieved["metadatas"], retrieved["documents"], strict=True
        )
    )
    answer = call_llm(
        [
            {
                "role": "system",
                "content": (
                    "You are a Tata Play policy assistant. Answer only from the supplied "
                    "policy excerpts. If they do not contain the answer, use this exact "
                    f"fallback: {FALLBACK_ANSWER} Do not invent policy details."
                ),
            },
            {
                "role": "user",
                "content": f"Policy excerpts:\n{context}\n\nQuestion: {question}",
            },
        ],
        config=config,
    )
    fallback = FALLBACK_ANSWER.casefold() in answer.casefold()
    return {
        "question": question,
        "answer": answer,
        "fallback": fallback,
        "sources": ";".join(
            sorted({item["source"] for item in retrieved["metadatas"]})
        ),
        "top_similarity": retrieved["max_similarity"],
    }


def answer_policy_eval(client, chunk_size: int, config: LLMConfig) -> None:
    collection = client.get_collection(
        f"policy_chunks_{chunk_size}",
        embedding_function=LocalHashEmbeddingFunction(),
    )
    evaluation = pd.read_csv(RAW / "policy_eval.csv").fillna("")
    answers = []
    for row in evaluation.itertuples(index=False):
        result = answer_policy_question(row.question, collection, config)
        result["expected_file"] = row.expected_file
        result["expected_fact"] = row.expected_fact
        result["expected_fact_in_answer"] = (
            bool(row.expected_fact)
            and row.expected_fact.casefold() in result["answer"].casefold()
        )
        answers.append(result)
    pd.DataFrame(answers).to_csv(REPORTS / "policy_eval_answers.csv", index=False)


def create_retention_briefs() -> None:
    priority = pd.read_csv(REPORTS / "top_15_revenue_at_risk.csv")
    subscribers = pd.read_csv(CLEAN / "subscribers_clean.csv")
    recharges = pd.read_csv(CLEAN / "recharges_clean.csv")
    training = json.loads((REPORTS / "model_training_summary.json").read_text(encoding="utf-8"))
    high_risk_threshold = float(training["validation_threshold"])
    recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"], errors="coerce")
    six_month_start = pd.Timestamp("2025-10-01")
    six_month_end = pd.Timestamp("2026-03-31")
    failed = recharges.loc[
        recharges["status"].eq("failed")
        & recharges["recharge_date"].between(six_month_start, six_month_end)
    ].groupby("subscriber_id").size()
    brief_dir = REPORTS / "retention_briefs"
    brief_dir.mkdir(parents=True, exist_ok=True)
    briefs = []

    subscriber_lookup = subscribers.set_index("subscriber_id")
    for row in priority.itertuples(index=False):
        subscriber = subscriber_lookup.loc[row.subscriber_id]
        failed_count = int(failed.get(row.subscriber_id, 0))
        closure_requested = subscriber["closure_request_logged"] == "Yes"
        is_high_risk = row.churn_probability >= high_risk_threshold or closure_requested
        risk_basis = (
            "A logged closure request"
            if closure_requested and row.churn_probability < high_risk_threshold
            else "High predicted churn risk"
        )
        if not is_high_risk:
            recommendation = "monitor_and_confirm"
            rationale = (
                "Priority is revenue-based, but predicted churn probability is below "
                "the selected high-risk threshold; monitor and confirm before an offer."
            )
        elif failed_count >= 3:
            recommendation = "auto_renew_setup_and_grace"
            rationale = (
                f"{risk_basis} and {failed_count} failed recharges in six "
                "months meet the policy rule for an auto-renew setup call and 7-day grace."
            )
        elif int(subscriber["tenure_months"]) >= 12:
            recommendation = "loyalty_discount_15_percent_three_cycles"
            rationale = (
                f"{risk_basis} and tenure of {int(subscriber['tenure_months'])} "
                "months meet the policy rule for a 15% discount on the next three recharges."
            )
        else:
            recommendation = "free_add_on_two_months"
            rationale = (
                f"{risk_basis} and tenure below 12 months meet the policy "
                "rule for a free add-on pack for two months."
            )
        brief = RetentionBrief.model_validate(
            {
                "subscriber_id": row.subscriber_id,
                "priority_rank": int(row.risk_rank),
                "risk_probability": float(row.churn_probability),
                "monthly_recharge_inr": float(row.monthly_recharge_inr),
                "monthly_revenue_at_risk_inr": float(row.revenue_at_risk_inr),
                "tenure_months": int(subscriber["tenure_months"]),
                "failed_recharges_last_six_months": failed_count,
                "recommendation": recommendation,
                "rationale": rationale,
                "checks_before_offer": [
                    "Retention desk approval is required.",
                    "Check for an offer accepted in the last 180 days.",
                    "Check for an active offer or coupon; offers cannot be combined.",
                    "Log subscriber ID, offer type, and reason.",
                ],
            }
        )
        briefs.append(brief.model_dump(mode="json"))
        content = (
            f"# Retention brief: {brief.subscriber_id}\n\n"
            f"- Priority rank: {brief.priority_rank} of 15\n"
            f"- Churn probability: {brief.risk_probability:.1%}\n"
            f"- Monthly recharge: INR {brief.monthly_recharge_inr:.2f}\n"
            f"- Estimated monthly revenue at risk: INR "
            f"{brief.monthly_revenue_at_risk_inr:.2f}\n"
            f"- Tenure: {brief.tenure_months} months\n"
            f"- Failed recharges in last six months: "
            f"{brief.failed_recharges_last_six_months}\n"
            f"- Recommendation: `{brief.recommendation}`\n\n"
            f"## Rationale\n\n{brief.rationale}\n\n"
            "## Verify before proceeding\n\n"
            + "\n".join(f"- {check}" for check in brief.checks_before_offer)
            + "\n"
        )
        (brief_dir / f"{brief.subscriber_id}.md").write_text(content, encoding="utf-8")

    if len(briefs) != 15:
        raise ValueError(f"Expected 15 retention briefs, created {len(briefs)}")
    (REPORTS / "retention_briefs.json").write_text(
        json.dumps(briefs, indent=2), encoding="utf-8"
    )


def run_local_workflows() -> tuple[chromadb.PersistentClient, int]:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    best_chunk_size = compare_policy_chunk_sizes(client)
    create_retention_briefs()
    return client, best_chunk_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Build Chroma indexes, compare retrieval, and write briefs without API calls.",
    )
    args = parser.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    client, best_chunk_size = run_local_workflows()
    print(f"Policy retrieval chose chunk size {best_chunk_size}.")
    print("Validated 15 retention briefs.")
    if args.local_only:
        return
    config = LLMConfig.from_env()
    classify_tickets(config)
    extract_all_tickets(config)
    answer_policy_eval(client, best_chunk_size, config)
    print("Classified 146 tickets with 3 prompts; extracted tickets and answered policy eval.")


if __name__ == "__main__":
    main()
