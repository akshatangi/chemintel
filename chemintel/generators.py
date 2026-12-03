"""Pluggable text generators for the demo and for API-based evaluation.

hf     : local Hugging Face model (optionally with a LoRA adapter). CPU is slow but works for small models.
openai : any OpenAI-compatible chat endpoint (OpenAI, Ollama at http://localhost:11434/v1, LM Studio, vLLM, ...).
Nothing here ships a key or a model; the user supplies them.
"""
import json, os, re, urllib.request


class HFGenerator:
    def __init__(self, model, adapter=None):
        from .modeling import load_model
        self.tok, self.model = load_model(model, adapter=adapter)

    def generate(self, prompt, max_new_tokens=300, temperature=0.2):
        import torch
        from .modeling import device_of
        if getattr(self.tok, "chat_template", None):
            prompt = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors="pt").to(device_of(self.model))
        with torch.no_grad():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                      temperature=max(temperature, 1e-5) if temperature > 0 else None,
                                      pad_token_id=self.tok.pad_token_id)
        return self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


class OpenAICompatGenerator:
    def __init__(self, model, base_url="https://api.openai.com/v1", api_key=None):
        self.model, self.base_url = model, base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "none")

    def generate(self, prompt, max_new_tokens=800, temperature=0.2):
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": max_new_tokens, "temperature": temperature}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"].strip()


GROQ_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"


class GroqGenerator(OpenAICompatGenerator):
    """Groq's OpenAI-compatible API. The key comes only from the GROQ_API_KEY environment variable (never stored in the repo).
    Only the question text is sent."""
    def __init__(self, model=GROQ_DEFAULT_MODEL, api_key=None):
        super().__init__(model, GROQ_URL, api_key or os.environ.get("GROQ_API_KEY", ""))

    @staticmethod
    def key_available():
        return bool(os.environ.get("GROQ_API_KEY", "").strip())

    def generate(self, prompt, max_new_tokens=1500, temperature=0.2):
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": max_new_tokens, "temperature": temperature}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.api_key,
                                              "User-Agent": "chemintel/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                out = json.loads(r.read())["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Groq HTTP {e.code}: {e.read()[:200].decode('utf-8', 'replace')}")
        if not out.strip():
            raise RuntimeError("Groq returned an empty reply")
        return out.strip()


NO_ANSWER = "The retrieved passages do not contain enough information to answer this."

RAG_QA_TEMPLATE = (
    "You are a careful chemistry assistant. Base your answer on the retrieved passages below. "
    "You may use numbers and constants that are stated in the question itself, and you may apply a formula "
    "that appears in the passages to them; show the formula and the steps. "
    "Do not use outside knowledge. Do not invent numbers, results, experiments or the user's data. "
    "Answer directly. Never comment on what the passages do or do not contain, and never say you are using general knowledge. "
    "Cite each passage you use as [1], [2]. If the passages do not contain the formula or facts needed, reply with exactly: "
    + NO_ANSWER + "\n\n{ctx}\nQuestion: {q}\nAnswer:")


_DECLINE_PATTERNS = [
    r"(passages?|documents?|context|excerpts?|sources?|text|retrieved (?:text|material|information))\W[^.\n]{0,80}?"
    r"(do(?:es)? not|don'?t|doesn'?t|did not|cannot|can'?t|fail(?:s)? to|lack|insufficient|not enough)\W[^.\n]{0,60}?"
    r"(contain|include|provide|mention|state|specify|cover|address|explain|describe|discuss|answer|have|enough|sufficient|reference|say)",
    r"(not|insufficient|no)\s+(enough|sufficient)\s+(information|context|detail|evidence)",
    r"no\s+(relevant|direct|explicit)\s+(information|passage|mention|answer|evidence)",
    r"(cannot|can'?t|unable to|not able to)\s+(be\s+)?(answer|answered|determine|determined|find)",
    r"not\s+(explicitly\s+)?(mentioned|referenced|stated|covered|discussed|found|provided|addressed)\s+in\s+(the\s+)?(provided|retrieved|given)?\s*(passages?|documents?|text|context|sources?)",
    r"outside\s+(of\s+)?(the\s+)?(provided|retrieved|given)?\s*(passages?|documents?|context)",
    r"(without|beyond)\s+(the\s+)?(provided|retrieved|given)\s+(passages?|documents?|context)",
    r"\b(they|these|those|it)\s+(do(?:es)?\s+not|don'?t|doesn'?t)\s+(provide|contain|give|explain|include|state|specify)",
    r"\b(i|we)\s+(cannot|can'?t|am unable to|are unable to)\s+(derive|answer|explain|conclude|determine|give|provide)",
    r"(no|not any)\s+(specific|quantitative|numerical)\s+(values?|formulas?|explanations?|constants?|information)",
]
_DECLINE_RE = [re.compile(x, re.I) for x in _DECLINE_PATTERNS]


def is_decline(text):
    """True if the model declined to answer from the passages, in the exact wording or any paraphrase.
    Small models rarely copy the required sentence, so this also matches common decline phrasings anywhere in the reply."""
    t = " ".join((text or "").split())
    if not t:
        return True
    if not (NO_ANSWER.lower() in t.lower() or any(r.search(t) for r in _DECLINE_RE)):
        return False
    # A reply whose last sentence is a decline is a decline, even if earlier sentences cite passages.
    sents = [x for x in re.split(r"(?<=[.!?])\s+|\n+", t) if x.strip()]
    if sents and (NO_ANSWER.lower() in sents[-1].lower() or any(r.search(sents[-1]) for r in _DECLINE_RE)):
        return True
    # Hedge-then-answer: "The passages do not say this directly. However, based on passage [1], pH = 2."
    # If any sentence that is not itself a decline cites a passage, treat the reply as grounded.
    for sent in re.split(r"(?<=[.!?])\s+|\n+", t):
        if re.search(r"\[\d+\]", sent) and not any(r.search(sent) for r in _DECLINE_RE):
            return False
    return True


_META_PAREN_RE = re.compile(r"\s*\((?=[^()]*\b(?:not|outside|beyond|isn'?t|aren'?t)\b)[^()]*(?:passages?|documents?|context|excerpts?|sources?)[^()]*\)", re.I)
_GENERAL_LEAD_RE = re.compile(r"^\s*(?:(?:however|but|that said|nevertheless|still|nonetheless)\b[,\s]*)?"
    r"(?:based on|using|from|according to|drawing on|relying on)\s+(?:general|standard|basic|common|well[- ]known|established)\s+"
    r"(?:chemical\s+|chemistry\s+)?(?:principles|knowledge|chemistry|facts)\s*,?\s*", re.I)
_BUT_LEAD_RE = re.compile(r"^\s*(?:however|but|that said|nevertheless|nonetheless)\b,?\s+", re.I)

def _cap(s):
    return s[:1].upper() + s[1:] if s else s

def clean_answer(text):
    """Remove decline and meta sentences ("The passages do not contain...", "(not provided in these passages)",
    "However, based on general principles,") from a reply that also contains a real answer.
    Keeps citations like [1]. If nothing would remain, returns the text unchanged."""
    if not text or not text.strip():
        return text
    out_lines, dropped = [], False
    for line in text.split("\n"):
        if not line.strip():
            out_lines.append(line)
            continue
        kept = []
        for sent in re.split(r"(?<=[.!?])\s+", line):
            s = _META_PAREN_RE.sub("", sent)
            s2 = _GENERAL_LEAD_RE.sub("", s)
            if s2 != s:
                s = _cap(s2)
            if not re.search(r"\[\d+\]", s) and (NO_ANSWER.lower() in s.lower() or any(r.search(s) for r in _DECLINE_RE)):
                dropped = True
                continue
            if dropped and not kept and not any(out_lines):
                s = _cap(_BUT_LEAD_RE.sub("", s))
            if s.strip():
                kept.append(s)
        if kept:
            out_lines.append(" ".join(kept))
    res = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    return res if res else text

def build_rag_prompt(question, passages, max_chars=900):
    ctx = "Retrieved passages (ChemPile text, may be irrelevant):\n" + "\n".join(
        f"[{i}] {p['text'][:max_chars]}" for i, p in enumerate(passages, 1)) if passages else ""
    return RAG_QA_TEMPLATE.format(ctx=ctx, q=question)


NOT_CHEMISTRY = "NOT_CHEMISTRY"
NOT_CHEMISTRY_MESSAGE = "This question does not look like a chemistry question, so ChemIntel will not answer it. Please ask something about chemistry."

FALLBACK_TEMPLATE = (
    "You are a friendly, knowledgeable chemistry tutor. The document collection did not cover the question below, "
    "so answer it from your own chemistry knowledge, the way you would explain it to a student. "
    "Be brief and direct: a few sentences, about 100 words at most, in plain text with no headings, no bullet lists and no long examples. "
    "Give the key formula or value only if it is really needed. "
    "Do not refuse and do not mention missing documents or passages. "
    "Only if the question is NOT about chemistry (including chemical engineering, materials, lab work, safety data), "
    "reply with exactly: " + NOT_CHEMISTRY + "\n"
    "The one limit: never make up experimental results or the user's own measurements; "
    "if the question depends on data you were not given, explain the method and say what is missing.\n\nQuestion: {q}\nAnswer:")


FALLBACK_MAX_TOKENS = 1200
FALLBACK_MAX_TOKENS_GROQ = 2000  # reasoning model: thinking tokens count too


def build_fallback_prompt(question):
    return FALLBACK_TEMPLATE.format(q=question)


_NOT_CHEM_RE = re.compile(r"(not|isn'?t|is not)\s+(a\s+)?(about|related to|a question about|really about|regarding)?\s*(a\s+)?chemistry|"
                          r"(unrelated|not related|does not (look|seem) to be)\b[^.\n]{0,40}chemistry|outside (the scope of )?chemistry", re.I)


def is_not_chemistry(text):
    """Exact marker anywhere, or a short reply that says the question is not about chemistry."""
    if NOT_CHEMISTRY in (text or "").upper().replace(" ", "_"):
        return True
    head = " ".join((text or "").split())[:160]
    return bool(_NOT_CHEM_RE.search(head))


def answer_question(gen, question, passages, temperature=0.2, allow_general=True, fallback_gen=None):
    """Returns (text, mode). mode is one of: 'documents', 'general', 'groq', 'groq_failed', 'not_chemistry', 'declined'.
    fallback_gen (e.g. GroqGenerator) answers when the documents do not; it only ever receives the question text.
    If it fails, the local model answers instead and mode is 'groq_failed'.
    1) strict answer from the passages; 2) if the passages are not enough, answer from the model's own knowledge
    (labelled by the caller as not from the documents) or say the question is not about chemistry."""
    if passages:
        out = gen.generate(build_rag_prompt(question, passages), temperature=temperature)
        if not is_decline(out):
            return clean_answer(out), "documents"
    if not allow_general:
        return NO_ANSWER, "declined"
    mode = "general"
    out = None
    if fallback_gen is not None:
        try:
            out = fallback_gen.generate(build_fallback_prompt(question), temperature=temperature, max_new_tokens=FALLBACK_MAX_TOKENS_GROQ)
            mode = "groq"
        except Exception:
            out, mode = None, "groq_failed"
    if out is None:
        out = gen.generate(build_fallback_prompt(question), temperature=temperature, max_new_tokens=FALLBACK_MAX_TOKENS)
    if is_not_chemistry(out):
        return NOT_CHEMISTRY_MESSAGE, "not_chemistry"
    return out, mode
