import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemintel.generators import clean_answer, is_decline, NO_ANSWER

SALT = """The retrieved passages do not contain enough information to answer this question about why adding salt raises the boiling point of water.

However, based on general chemical principles (not provided in these passages), colligative properties explain that solutes like salt dissociate into ions when dissolved in water. The presence of these ions lowers the vapor pressure of the solution and increases the boiling point elevation ((\\Delta T_b)) according to the formula:

[ \\Delta T_b = i \\cdot K_b \\cdot m ]

where i is the van't Hoff factor and K_b for water is 0.51.
[5] provides a specific example: adding 1 mole of CaCl2 in 1 liter of water raises the boiling point by 1.53 C.
Thus, while salt technically raises the boiling point, the effect is practically insignificant for cooking pasta."""

HCL = "The passages do not say this directly. However, based on passage [1], a strong acid dissociates fully, so 0.01 M HCl has pH = 2."

def check():
    out = clean_answer(SALT)
    low = out.lower()
    assert "do not contain" not in low and "not provided" not in low and "general chemical principles" not in low, out
    assert out.startswith("Colligative properties explain"), out
    assert "[5] provides" in out and "\\Delta T_b = i" in out and "Thus, while salt" in out, out
    assert not is_decline(SALT)
    h = clean_answer(HCL)
    assert h == "Based on passage [1], a strong acid dissociates fully, so 0.01 M HCl has pH = 2.", h
    assert clean_answer("Plain grounded answer with [1]. pH = 2.") == "Plain grounded answer with [1]. pH = 2."
    assert clean_answer(NO_ANSWER) == NO_ANSWER
    assert is_decline(NO_ANSWER)
    print("ok")

if __name__ == "__main__":
    check()
