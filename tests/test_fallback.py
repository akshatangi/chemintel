from chemintel.generators import answer_question, is_decline, is_not_chemistry, NO_ANSWER, NOT_CHEMISTRY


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

REAL = ("The retrieved passages do not contain enough information to answer this question about why adding salt raises the boiling point of water.\n\n"
        "For reference, the boiling-point elevation effect is described by the formula: dTb = i Kb m. "
        "However, this formula is not explicitly referenced in the provided passages. The text only discusses freezing-point depression.")
PARAPHRASES = [REAL,
    "The passages do not mention boiling point elevation.",
    "The provided documents don't explain this.",
    "I cannot answer this from the given context.",
    "There is no relevant information in the passages about this topic.",
    "Not enough information is available in the retrieved text.",
    "This is not mentioned in the provided passages.",
    "Unfortunately the context does not cover that.",
    "",
]
GOOD = ["The retrieved passages do not contain enough information to answer this directly. However, based on passage [1], HCl is a strong acid, "
        "so [H+] = 0.01 M and pH = -log10(0.01) = 2.00.",
        "The passages do not state this explicitly. According to [2], salt lowers vapor pressure, so the boiling point rises.",
        "A 0.01 M HCl solution is a strong acid, so pH = -log10(0.01) = 2 [1].",
        "Salt lowers the vapor pressure, so a higher temperature is needed to boil [2]."]

def test_is_decline():
    for x in PARAPHRASES: assert is_decline(x), x
    for x in GOOD: assert not is_decline(x), x

def test_paraphrased_decline_triggers_fallback():
    for x in PARAPHRASES[:-1]:
        g = G([x, "Own knowledge answer"]); assert answer_question(g, "q", P) == ("Own knowledge answer", "general"), x

def test_paraphrased_not_chemistry():
    for x in ["NOT_CHEMISTRY", "NOT CHEMISTRY.", "This is not a chemistry question.", "This question is not about chemistry, so I cannot help.",
              "That is unrelated to chemistry."]:
        assert is_not_chemistry(x), x
        g = G([REAL, x]); assert answer_question(g, "who won the 2011 cricket world cup", P)[1] == "not_chemistry"
    assert not is_not_chemistry("2-butanol. Chemistry naming follows IUPAC rules.")

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f()
    print("ok")
