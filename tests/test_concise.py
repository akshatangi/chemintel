import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from chemintel import generators as g

class Rec:
    def __init__(self, out): self.out, self.kw, self.prompts = out, [], []
    def generate(self, prompt, **kw):
        self.prompts.append(prompt); self.kw.append(kw); return self.out

p = g.build_fallback_prompt("why does salt raise boiling point")
assert "100 words" in p and "no headings" in p
loc = Rec("Salt lowers vapor pressure so water boils higher.")
out, mode = g.answer_question(loc, "q", [], fallback_gen=None)
assert mode == "general" and loc.kw[-1]["max_new_tokens"] >= 1200
gq = Rec("Short answer.")
out, mode = g.answer_question(loc, "q", [], fallback_gen=gq)
assert mode == "groq" and gq.kw[-1]["max_new_tokens"] >= 1200
print("ok")
