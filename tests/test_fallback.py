from chemintel.generators import answer_question, NO_ANSWER, NOT_CHEMISTRY


class G:
    def __init__(self, replies): self.replies, self.prompts = list(replies), []
    def generate(self, prompt, **kw):
        self.prompts.append(prompt); return self.replies.pop(0)

P = [{"text": "Boiling point elevation passage."}]

def test_documents():
    g = G(["Answer [1]"]); assert answer_question(g, "q", P) == ("Answer [1]", "documents") and len(g.prompts) == 1

def test_general_after_decline():
    g = G([NO_ANSWER, "Own knowledge"]); assert answer_question(g, "q", P) == ("Own knowledge", "general")
    assert "NOT about chemistry" in g.prompts[1]

def test_no_passages_goes_general():
    g = G(["Own"]); assert answer_question(g, "q", []) == ("Own", "general")

def test_not_chemistry():
    g = G([NO_ANSWER, NOT_CHEMISTRY]); assert answer_question(g, "who won the cricket match", P)[1] == "not_chemistry"

def test_general_disabled():
    g = G([NO_ANSWER]); assert answer_question(g, "q", P, allow_general=False) == (NO_ANSWER, "declined")

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f()
    print("ok")
