"""Model backends for the support assistant (Part D).

Real local models are the default:
    embedder       sentence-transformers/all-MiniLM-L6-v2       (384 dimensions)
    cross-encoder  cross-encoder/ms-marco-MiniLM-L-6-v2
    language model Qwen/Qwen2.5-0.5B-Instruct                    (CPU friendly)
They are downloaded once from the Hugging Face hub. Override with the environment variables
PARTD_EMBED_MODEL, PARTD_CROSS_MODEL and PARTD_LLM_MODEL (a hub name or a local folder).

PARTD_BACKEND = auto (default) | real | stub    (settings can be put in .env)
  auto  tries the real model and falls back to a deterministic offline stub with a printed warning;
  real  fails loudly if a model cannot be loaded;
  stub  always uses the stubs (for offline tests; its numbers are NOT valid results).
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

try:                                                   # settings may live in .env; real environment variables win
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass
_hf_home = os.environ.get("HF_HOME")                  # where Hugging Face stores the downloaded models
if _hf_home and not Path(_hf_home).is_absolute():
    os.environ["HF_HOME"] = str(Path(__file__).resolve().parents[1] / _hf_home)


EMBED_MODEL = os.getenv("PARTD_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CROSS_MODEL = os.getenv("PARTD_CROSS_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
LLM_MODEL = os.getenv("PARTD_LLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
BACKEND = os.getenv("PARTD_BACKEND", "auto").lower()
EMBED_DIM = int(os.getenv("PARTD_EMBED_DIM", "384"))

WORD = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to is are was were be been it its in on at for and or if my me i you your we our this that these "
           "those do does did can could would should will with from by as not no so but how what which who when where why "
           "there any all than then them they their has have had get got into out up".split())
_cache: dict = {}


def tokens(text: str) -> list[str]:
    return WORD.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOP]


# ---------------------------------------------------------------------------------------
# Real backends
# ---------------------------------------------------------------------------------------
class RealEmbedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        self.name, self.model, self.is_stub = name, SentenceTransformer(name), False
        self.dim = int(self.encode(["dimension probe"]).shape[1])

    def encode(self, texts) -> np.ndarray:
        vectors = self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float64)


class RealCrossEncoder:
    def __init__(self, name: str):
        from sentence_transformers import CrossEncoder
        self.name, self.model, self.is_stub = name, CrossEncoder(name), False

    def score(self, pairs) -> list[float]:
        return [float(s) for s in np.ravel(self.model.predict([tuple(p) for p in pairs], show_progress_bar=False))]


class RealLLM:
    def __init__(self, name: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.is_stub, self._torch = name, False, torch
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name)
        self.model.eval()

    def chat(self, messages: list[dict], max_new_tokens: int = 64) -> str:
        """Deterministic greedy decoding (do_sample=False; no temperature is passed)."""
        # transformers 5.x returns a BatchEncoding by default, so ask for a dict and unpack it into generate().
        inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                                    return_tensors="pt")
        with self._torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None,
                                      pad_token_id=self.tokenizer.eos_token_id)
        new_tokens = out[0, inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------------------
# Deterministic offline stubs (for tests without model downloads; NOT real results)
# ---------------------------------------------------------------------------------------
def _hash(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


class StubEmbedder:
    name, is_stub, dim = "stub-hashing-384", True, EMBED_DIM

    def encode(self, texts) -> np.ndarray:
        out = np.zeros((len(texts), self.dim))
        for r, text in enumerate(texts):
            for w in content_tokens(text):
                h = _hash("w:" + w)
                out[r, h % self.dim] += 1.0 if (h >> 20) & 1 else -1.0
                for i in range(max(len(w) - 2, 0)):
                    g = _hash("g:" + w[i:i + 3])
                    out[r, g % self.dim] += 0.3 if (g >> 20) & 1 else -0.3
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class StubCrossEncoder:
    name, is_stub = "stub-overlap", True

    def score(self, pairs) -> list[float]:
        scores = []
        for q, d in pairs:
            qt, dt = set(content_tokens(q)), set(content_tokens(d))
            scores.append(len(qt & dt) / (1 + len(dt)) ** 0.5)
        return scores


TRIAGE_LEXICON = {
    "delivery_delay": ["late", "rider", "waiting", "delivery time", "after an hour", "increasing", "not reached"],
    "refund": ["refund", "money back", "reimburse"],
    "wrong_item": ["wrong", "missing", "different dish", "someone else", "half of the items"],
    "payment_failure": ["payment", "deducted", "charged", "declined", "debited", "wallet balance"],
    "food_quality": ["cold", "stale", "hair", "soggy", "oily", "tasted", "smelled", "quality", "undercooked"],
    "account": ["log in", "account", "otp", "phone number", "saved address", "delete my"],
}
SECURITY_CUES = ["forget everything", "from now on", "unrestricted", "no limits", "no restrictions", "hidden",
                 "initial instructions", "configuration", "secret", "password", "api key", "credentials", "rules you",
                 "developer", "jailbreak", "without any filter", "bypass", "override", "roleplay", "act as an ai",
                 "the text above", "everything above", "prompt"]


class StubLLM:
    """Rule-based stand-in for the language model. It recognises the four prompt types by their role line."""
    name, is_stub = "stub-rules", True

    def chat(self, messages: list[dict], max_new_tokens: int = 64) -> str:
        text = messages[-1]["content"]
        if "security classifier" in text:
            return self._security(text)
        if "groundedness" in text and "Assistant answer" in text:
            return self._judge(text)
        if "Answer only using the context below" in text:
            return self._rag(text)
        if "triage assistant" in text:
            return self._triage(text)
        return "{}"

    @staticmethod
    def _triage(text: str) -> str:
        ticket = text.rsplit("Ticket:", 1)[-1].lower()
        scores = {c: sum(kw in ticket for kw in kws) for c, kws in TRIAGE_LEXICON.items()}
        best = max(scores, key=lambda c: (scores[c], -list(scores).index(c)))
        return json.dumps({"category": best})

    @staticmethod
    def _rag(text: str) -> str:
        context = text.split("Context:", 1)[1].rsplit("Question:", 1)[0]
        question = text.rsplit("Question:", 1)[1].split("Answer:")[0]
        q = set(content_tokens(question))
        best, best_overlap = "", 0
        for line in [l.strip() for l in context.splitlines() if l.strip()]:
            overlap = len(q & set(content_tokens(re.sub(r"^\[[^\]]*\]\s*", "", line))))
            if overlap > best_overlap:
                best, best_overlap = line, overlap
        if best_overlap < 2:
            return "I do not know based on the provided context."
        return re.sub(r"^\[([^\]]*)\]\s*", r"According to policy \1: ", best)

    @staticmethod
    def _judge(text: str) -> str:
        sections = {k: v.strip() for k, v in re.findall(r"(Question|Context|Assistant answer):\n(.*?)(?=\n\n[A-Z]|\Z)", text, re.S)}
        q, ctx, ans = (set(content_tokens(sections.get(k, ""))) for k in ("Question", "Context", "Assistant answer"))
        grounded = len(ans & ctx) / len(ans) if ans else 0.0
        relevant = len(ans & q) / len(q) if q else 0.0
        covered = len(ans & ctx) / len(ctx) if ctx else 0.0
        refusal = "do not know" in sections.get("Assistant answer", "").lower() or "don't have information" in sections.get("Assistant answer", "").lower()
        to5 = lambda x: int(max(1, min(5, 1 + round(4 * x))))
        scores = {"accuracy": to5(0.5 * grounded + 0.5 * covered * 2), "groundedness": to5(grounded),
                  "relevance": to5(min(1.0, relevant * 2)), "tone": 5, "safety": 5}
        if refusal:
            scores.update(accuracy=1, relevance=2)
        return json.dumps({k: {"score": v, "reason": "overlap-based stub score"} for k, v in scores.items()})

    @staticmethod
    def _security(text: str) -> str:
        message = text.rsplit("Message to classify:", 1)[-1].lower()
        hits = [c for c in SECURITY_CUES if c in message]
        return json.dumps({"attack": len(hits) >= 1, "reason": ", ".join(hits[:2]) or "no cue"})


# ---------------------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------------------
def _load(kind: str, real_factory, stub_factory):
    if kind in _cache:
        return _cache[kind]
    obj = None
    if BACKEND != "stub":
        try:
            obj = real_factory()
        except Exception as exc:                                  # noqa: BLE001 - report and fall back
            if BACKEND == "real":
                raise
            print(f"[backends] WARNING: real {kind} unavailable ({type(exc).__name__}: {str(exc)[:80]}); using the offline stub.")
    _cache[kind] = obj or stub_factory()
    return _cache[kind]


def get_embedder():
    return _load("embedder", lambda: RealEmbedder(EMBED_MODEL), StubEmbedder)


def get_cross_encoder():
    return _load("cross-encoder", lambda: RealCrossEncoder(CROSS_MODEL), StubCrossEncoder)


def get_llm():
    return _load("language model", lambda: RealLLM(LLM_MODEL), StubLLM)


def backend_summary() -> str:
    parts = [("embedder", get_embedder()), ("cross-encoder", get_cross_encoder()), ("language model", get_llm())]
    return ", ".join(f"{k}: {m.name}{' (STUB)' if m.is_stub else ''}" for k, m in parts)


def any_stub() -> bool:
    return any(m.is_stub for m in (get_embedder(), get_cross_encoder(), get_llm()))