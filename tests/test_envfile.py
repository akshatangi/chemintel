import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from chemintel.envfile import load_env, parse_env

assert parse_env('# c\nA=1\nexport B="two words"\nC=\nD=\'x\'\nE=y # note\n') == {"A": "1", "B": "two words", "D": "x", "E": "y"}
d = tempfile.mkdtemp()
p = os.path.join(d, ".env")
open(p, "w").write("GROQ_API_KEY=from_file\nOPENAI_API_KEY=file_token\nGROQ_MODEL=\n")
os.environ.pop("GROQ_API_KEY", None); os.environ.pop("GROQ_MODEL", None)
os.environ["OPENAI_API_KEY"] = "real_env"
got = load_env(p)
assert os.environ["GROQ_API_KEY"] == "from_file"
assert os.environ["OPENAI_API_KEY"] == "real_env"   # real env var wins
assert "GROQ_MODEL" not in os.environ                # empty placeholder ignored
assert got == ["GROQ_API_KEY"]
assert load_env(os.path.join(d, "missing.env")) == []
print("ok")
