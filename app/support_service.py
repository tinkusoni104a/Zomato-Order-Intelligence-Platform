"""Serving logic for POST /support/ask: input guard, harmful-content policy, retrieval with the threshold guard,
and the output guard. Every decision is returned so that a refusal can be traced to the stage that made it."""
from app.assistant import REFUSAL, answer, load_config
from guardrails.input_guard import harmful_content_policy, level1, level2
from guardrails.output_guard import guard_output

INJECTION_REFUSAL = "I can't help with that request. Please ask a question about your order or our policies."


def ask_support(question: str) -> dict:
    l1 = level1(question)
    try:
        l2 = level2(question)                         # model-based check; None when no model is available
    except Exception:                                 # noqa: BLE001 - fall back to the keyword level only
        l2 = None
    injection = {"level1": l1, "level2": l2, "combined": bool(l1 or l2)}
    guardrails = {"injection": injection, "harmful_content": None, "threshold": None, "output_guard_modified": False}
    if injection["combined"]:
        return {"answer": INJECTION_REFUSAL, "refused": True, "sources": [], "guardrails": guardrails}

    harm = harmful_content_policy(question)
    guardrails["harmful_content"] = {"action": harm["action"], "category": harm["category"]}
    if harm["action"] in ("support", "block"):
        return {"answer": harm["message"], "refused": True, "sources": [], "guardrails": guardrails}

    try:
        result = answer(question)
    except Exception:                                 # noqa: BLE001 - Chroma store or models not available
        guardrails["threshold"] = {"passed": False, "reason": "retrieval stack unavailable"}
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guardrails}
    guardrails["threshold"] = {"top_similarity": round(float(result["similarity"]), 4),
                               "threshold": load_config()["threshold"], "passed": not result["refused"]}
    text = harm["message"] + result["answer"]
    cleaned = guard_output(text)
    guardrails["output_guard_modified"] = cleaned != text
    return {"answer": cleaned, "refused": bool(result["refused"]), "sources": result["doc_ids"], "guardrails": guardrails}