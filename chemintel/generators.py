"""Pluggable text generators for the demo and for API-based evaluation.

hf     : local Hugging Face model (optionally with a LoRA adapter). CPU is slow but works for small models.
openai : any OpenAI-compatible chat endpoint (OpenAI, Ollama at http://localhost:11434/v1, LM Studio, vLLM, ...).
Nothing here ships a key or a model; the user supplies them.
"""
import json, os, urllib.request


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


NO_ANSWER = "The retrieved passages do not contain enough information to answer this."

RAG_QA_TEMPLATE = (
    "You are a careful chemistry assistant. Base your answer on the retrieved passages below. "
    "You may use numbers and constants that are stated in the question itself, and you may apply a formula "
    "that appears in the passages to them; show the formula and the steps. "
    "Do not use outside knowledge. Do not invent numbers, results, experiments or the user's data. "
    "Cite each passage you use as [1], [2]. If the passages do not contain the formula or facts needed, reply with exactly: "
    + NO_ANSWER + "\n\n{ctx}\nQuestion: {q}\nAnswer:")


def build_rag_prompt(question, passages, max_chars=900):
    ctx = "Retrieved passages (ChemPile text, may be irrelevant):\n" + "\n".join(
        f"[{i}] {p['text'][:max_chars]}" for i, p in enumerate(passages, 1)) if passages else ""
    return RAG_QA_TEMPLATE.format(ctx=ctx, q=question)


NOT_CHEMISTRY = "NOT_CHEMISTRY"
NOT_CHEMISTRY_MESSAGE = "This question does not look like a chemistry question, so ChemIntel will not answer it. Please ask something about chemistry."

FALLBACK_TEMPLATE = (
    "You are a careful chemistry assistant. The question below could not be answered from the document collection. "
    "If it is NOT about chemistry (including chemical engineering, materials, lab work, safety data), reply with exactly: "
    + NOT_CHEMISTRY + "\n"
    "If it is about chemistry, answer it from your own general chemistry knowledge. Be concise, show formulas and steps, "
    "and say so plainly if you are unsure. Do not invent numbers, experimental results or the user's own data; "
    "if the question depends on data you were not given, say what is missing.\n\nQuestion: {q}\nAnswer:")


def build_fallback_prompt(question):
    return FALLBACK_TEMPLATE.format(q=question)


def answer_question(gen, question, passages, temperature=0.2, allow_general=True):
    """Returns (text, mode). mode is one of: 'documents', 'general', 'not_chemistry', 'declined'.
    1) strict answer from the passages; 2) if the passages are not enough, answer from the model's own knowledge
    (labelled by the caller as not from the documents) or say the question is not about chemistry."""
    if passages:
        out = gen.generate(build_rag_prompt(question, passages), temperature=temperature)
        if NO_ANSWER.lower() not in out.lower():
            return out, "documents"
    if not allow_general:
        return NO_ANSWER, "declined"
    out = gen.generate(build_fallback_prompt(question), temperature=temperature)
    if NOT_CHEMISTRY in out.upper().replace(" ", "_"):
        return NOT_CHEMISTRY_MESSAGE, "not_chemistry"
    return out, "general"
