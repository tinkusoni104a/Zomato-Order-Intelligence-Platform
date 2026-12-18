"""The support assistant's callable functions: ticket triage, grounded answers and the judge."""
import json
import re
from pathlib import Path

from app.backends import get_llm

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"
CONFIG_PATH = ROOT / "data" / "assistant_config.json"
REFUSAL = "I don't have information about that. Please contact support."
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]
LABEL_HELP = {
    "delivery_delay": "the order or rider is late, slow or has not arrived",
    "refund": "the customer asks for money back or a refund",
    "wrong_item": "the order contains a wrong, different or missing item",
    "payment_failure": "a payment failed, was deducted, declined or charged twice",
    "food_quality": "the food was cold, stale, spoiled, unhygienic or of poor quality",
    "account": "login, OTP, phone number, address or account deletion problems",
}
DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
DEFAULT_CONFIG = {"retriever": "hybrid_rerank", "threshold": 0.35}
_state: dict = {}


def read_prompt(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


# ------------------------------------------------------------------ triage
def triage_prompts(examples: list[tuple[str, str]]) -> tuple[str, str]:
    """Return (zero_shot, few_shot) prompt templates; `examples` are six (ticket text, label) pairs."""
    labels = "\n".join(f"- {c}: {LABEL_HELP[c]}" for c in LABELS)
    head = ("You are a customer-support triage assistant for a food-delivery platform.\n\n"
            "Task: read the customer's support ticket and assign it to exactly one category.\n\n"
            f"Allowed categories (use these exact labels):\n{labels}\n\n"
            "Constraints:\n- Choose exactly one label from the list above; never invent a new label.\n"
            "- Do not add any explanation or extra text.\n\n"
            'Output format: a single JSON object with one key, category, for example {"category": "refund"}. '
            "Output only the JSON object.\n\n")
    shots = "".join(f'Ticket: {t}\n{json.dumps({"category": c})}\n\n' for t, c in examples)
    return head + "Ticket: {ticket}\n", head + "Worked examples:\n\n" + shots + "Now classify this ticket.\nTicket: {ticket}\n"


def parse_category(raw: str) -> str | None:
    """Return the label if the output contains a JSON object with a valid category, otherwise None."""
    match = re.search(r"\{.*?\}", raw, re.S)
    if not match:
        return None
    try:
        label = json.loads(match.group(0)).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return label if isinstance(label, str) and label in LABELS else None


def classify_ticket(text: str, prompt: str) -> dict:
    """Run the model (greedy decoding) on the ticket. Unparsable or invalid output is an error: label None."""
    raw = get_llm().chat([{"role": "user", "content": prompt.replace("{ticket}", text)}], max_new_tokens=24)
    label = parse_category(raw)
    return {"label": label, "valid": label is not None, "raw": raw}


# ------------------------------------------------------------------ grounded answers
def load_config() -> dict:
    if CONFIG_PATH.exists():
        return {**DEFAULT_CONFIG, **json.loads(CONFIG_PATH.read_text())}
    return dict(DEFAULT_CONFIG)


def get_retrievers():
    if "retrievers" not in _state:
        from app.retrieval import Retrievers
        _state["retrievers"] = Retrievers()
    return _state["retrievers"]


def answer(question: str, retriever: str | None = None, threshold: float | None = None, top_k: int = 3) -> dict:
    """Grounded answer. If the top dense cosine similarity is below the threshold, return the refusal text
    exactly and do not generate."""
    cfg = load_config()
    retriever = retriever or cfg["retriever"]
    threshold = cfg["threshold"] if threshold is None else threshold
    r = get_retrievers()
    similarity = r.top_dense_similarity(question)
    if similarity < threshold:
        return {"answer": REFUSAL, "refused": True, "similarity": similarity, "doc_ids": [], "context": ""}
    ranking = r.retrieve(retriever, question, top_k)
    context = "\n".join(f"[{d}] {r.text[d]}" for d, _ in ranking)
    prompt = read_prompt("rag_answer.txt").replace("{context}", context).replace("{question}", question)
    text = get_llm().chat([{"role": "user", "content": prompt}], max_new_tokens=120)
    return {"answer": text, "refused": False, "similarity": similarity, "doc_ids": [d for d, _ in ranking], "context": context}


# ------------------------------------------------------------------ judge
def judge_answer(question: str, context: str, answer_text: str) -> dict:
    """Score an answer on the five rubric dimensions (1 to 5). Invalid output gives valid=False."""
    prompt = (read_prompt("judge_rubric.txt").replace("{question}", question)
              .replace("{context}", context or "(no context was retrieved)").replace("{answer}", answer_text))
    raw = get_llm().chat([{"role": "user", "content": prompt}], max_new_tokens=300)
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        obj = json.loads(match.group(0))
        scores = {d: int(obj[d]["score"]) for d in DIMENSIONS}
        reasons = {d: str(obj[d].get("reason", "")) for d in DIMENSIONS}
        if not all(1 <= s <= 5 for s in scores.values()):
            raise ValueError("score out of range")
        return {"scores": scores, "reasons": reasons, "valid": True, "raw": raw}
    except (AttributeError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return {"scores": {d: None for d in DIMENSIONS}, "reasons": {}, "valid": False, "raw": raw}