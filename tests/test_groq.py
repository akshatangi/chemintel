import os
from chemintel.generators import answer_question, GroqGenerator, NO_ANSWER, NOT_CHEMISTRY, NOT_CHEMISTRY_MESSAGE, GROQ_URL, GROQ_DEFAULT_MODEL


class G:
    def __init__(self, replies): self.replies, self.prompts = list(replies), []
    def generate(self, prompt, **kw):
        self.prompts.append(prompt); return self.replies.pop(0)

class Boom:
    def generate(self, prompt, **kw): raise RuntimeError("401")

P = [{"text": "SECRETPASSAGETEXT"}]

def test_groq_answers_after_decline():
    local, groq = G([NO_ANSWER]), G(["Salt raises it."])
    assert answer_question(local, "salt?", P, fallback_gen=groq) == ("Salt raises it.", "groq")
    assert len(local.prompts) == 1 and "salt?" in groq.prompts[0] and "SECRETPASSAGETEXT" not in groq.prompts[0]

def test_groq_not_used_when_documents_answer():
    local, groq = G(["Answer [1]"]), G(["x"])
    assert answer_question(local, "q", P, fallback_gen=groq) == ("Answer [1]", "documents") and not groq.prompts

def test_no_key_means_local_as_before():
    local = G([NO_ANSWER, "Own"])
    assert answer_question(local, "q", P, fallback_gen=None) == ("Own", "general")

def test_groq_failure_falls_back_to_local():
    local = G([NO_ANSWER, "Own"])
    assert answer_question(local, "q", P, fallback_gen=Boom()) == ("Own", "groq_failed")

def test_groq_not_chemistry():
    local, groq = G([NO_ANSWER]), G([NOT_CHEMISTRY])
    assert answer_question(local, "cricket", P, fallback_gen=groq) == (NOT_CHEMISTRY_MESSAGE, "not_chemistry")

def test_groq_disabled_by_allow_general():
    local, groq = G([NO_ANSWER]), G(["x"])
    assert answer_question(local, "q", P, allow_general=False, fallback_gen=groq)[1] == "declined" and not groq.prompts

def test_key_only_from_env():
    os.environ.pop("GROQ_API_KEY", None); assert not GroqGenerator.key_available()
    os.environ["GROQ_API_KEY"] = "test"; assert GroqGenerator.key_available()
    g = GroqGenerator(); assert g.base_url == GROQ_URL and g.model == GROQ_DEFAULT_MODEL and g.api_key == "test"
    os.environ.pop("GROQ_API_KEY")

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f()
    print("ok")
