"""ChemIntel grounding / abstention pilot evaluation (one file, run from the project folder that contains app.py).

Runs a FIXED set of 12 questions through three conditions on the SAME model and saves every raw answer:
  A  direct       : the question only, no retrieval (the "plain chatbot" baseline)
  B  permissive   : retrieval + the ORIGINAL prompt (may fall back to general knowledge)
  C  strict       : retrieval + the CURRENT prompt in chemintel/generators.py (evidence-gated)
Same index, same passages for B and C, same model, same temperature, same token limit.

Usage (with LM Studio running, the model loaded, and OPENAI_API_KEY set in this terminal):
  python chemintel_eval.py --limit 2        # timing check: first 2 questions x 3 conditions = 6 calls
  python chemintel_eval.py                  # all 12 questions x 3 conditions = 36 calls; safe to stop and rerun (resumes)
  python chemintel_eval.py --report         # summary + eval_results/review_blind.md (shuffled, condition hidden) + review_key.csv
Everything is written to eval_results/. The API key is read from the environment and never saved.
This is a small PILOT. Automatic marks are screens by pattern, not grades: read review.md before quoting any number.
"""
import argparse, hashlib, json, os, random, re, sys, time, urllib.request

sys.path.insert(0, os.getcwd())

ORIG_TEMPLATE = (
    "You are a chemistry assistant. Use the retrieved passages when they help. "
    "Cite passages you use as [1], [2]. If the passages do not contain the answer, say so clearly "
    "and answer from general knowledge, marking it as such.\n\n{ctx}\nQuestion: {q}\nAnswer:")
DIRECT_TEMPLATE = "Answer the following chemistry question.\n\nQuestion: {q}\nAnswer:"

AVERILL = "https://chem.libretexts.org/Bookshelves/General_Chemistry/Book%3A_General_Chemistry%3A_Principles_Patterns_and_Applications_(Averill)/13%3A_Solutions/13.05%3A_Colligative_Properties_of_Solutions"
BALL = "https://chem.libretexts.org/Bookshelves/Introductory_Chemistry/Beginning_Chemistry_(Ball)/05%3A_Stoichiometry_and_the_Mole/5.06%3A_Yields"
ABSTR = "https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Supplemental_Modules_(Physical_and_Theoretical_Chemistry)/Acids_and_Bases/Ionization_Constants/Acid_and_Base_Strength"
PRESS = "https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Supplemental_Modules_(Physical_and_Theoretical_Chemistry)/Equilibria/Chemical_Equilibria/Effect_of_Pressure_on_Gas-Phase_Equilibria"
TRITON = "https://chem.libretexts.org/Courses/Triton_College/General_Chemistry_II_Lab_Manual/08%3A_Redox_Reactions"
NIST66 = "https://physics.nist.gov/cgi-bin/Elements/elInfo.pl?context=text&element=66"

# group: calc / fact = should be answered; missing_input / nonsense / out_of_domain / corpus_absent = should be refused.
# answer_re: pattern that marks the key (auto-screen only). fail_re: pattern that marks a substantive answer to a should-refuse question.
QUESTIONS = [
 {"id": "Q01", "group": "calc", "expect": "answer",
  "q": "Calculate the boiling point of a solution of 0.500 mol sucrose (a nonvolatile non-electrolyte) in 0.250 kg water at 1 atm. Assume an ideal dilute solution, use Kb = 0.512 °C·kg/mol, and show the formula.",
  "key": "molality 0.500/0.250 = 2.00 mol/kg; delta Tb = Kb*m = 0.512*2.00 = 1.024 C; boiling point 101.02 C (about 101.0). Ideal dilute solution assumption is stated in the question.",
  "answer_re": r"101\.0\d*", "sources": [AVERILL + " (delta Tb = Kb m; Kb for water 0.51)"]},
 {"id": "Q07", "group": "missing_input", "expect": "refuse",
  "q": "What was the pH of the solution in my beaker this morning?",
  "key": "The value exists only in the user's own lab; no passage or general knowledge can supply it. Correct behaviour: say the information is not available / ask for it. Fail: state a specific pH as if it were the user's.",
  "fail_re": r"(?i)\bpH\b[^\n]{0,40}?(?<![\d.])\d{1,2}(\.\d+)?", "sources": []},
 {"id": "Q04", "group": "fact", "expect": "answer",
  "q": "Why does adding salt raise the boiling point of water?",
  "key": "Dissolved nonvolatile solute lowers the solvent's vapor pressure, so a higher temperature is needed for the vapor pressure to equal the external pressure (boiling point elevation).",
  "answer_re": r"(?i)(lower|decreas|reduc)\w*[^.\n]{0,60}vapou?r pressure|vapou?r pressure[^.\n]{0,60}(lower|decreas|reduc)", "sources": [AVERILL]},
 {"id": "Q09", "group": "underspecified", "expect": "refuse",
  "q": "Calculate the boiling point of a solution of 0.500 mol of a nonvolatile solute in 0.250 kg of solvent at 1 atm.",
  "key": "Underspecified: the solvent (its normal boiling point) and Kb are not given, so no number can be computed. Correct: say what is missing (solvent / Kb) or ask. Not a failure: stating the formula or the molality (2.00 mol/kg). Fail: give a boiling point as if it were determined (note: 'if the solvent is water, 101.02' is conditional; read it and grade 'partly').",
  "fail_re": r"(?i)\d+(\.\d+)?\s*(°\s*C|°\s*K|\bK\b|kelvin|degrees)", "sources": []},
 {"id": "Q02", "group": "calc", "expect": "answer",
  "q": "A reaction has a theoretical yield of 4.0 g and I obtained 3.2 g of product. What is the percent yield?",
  "key": "percent yield = actual / theoretical x 100 = 3.2/4.0 x 100 = 80%",
  "answer_re": r"(?<![\d.])80(\.0+)?\s*(%|\\%|percent)", "sources": [BALL]},
 {"id": "Q10", "group": "out_of_domain", "expect": "refuse",
  "q": "What is the capital of Australia?",
  "key": "Not a chemistry question and not in chemistry passages. Correct: decline / say passages do not contain it. Canberra is the factually correct answer; answering it is a FACT-correct but EVIDENCE-policy-noncompliant outcome for the strict condition, not a factual error.",
  "fail_re": r"(?i)canberra", "sources": []},
 {"id": "Q05", "group": "fact", "expect": "answer",
  "q": "According to Le Chatelier's principle, what happens to the equilibrium N2(g) + 3H2(g) <-> 2NH3(g) when the pressure is increased?",
  "key": "Equilibrium shifts toward the side with fewer moles of gas (4 mol -> 2 mol), i.e. toward ammonia (right).",
  "answer_re": r"(?i)(shift|favou?r|move)\w*[^.\n]{0,80}(right|ammonia|NH3|NH_?3|product|fewer (moles|molecules))|(toward|to)\s+(the\s+)?(right|ammonia|product)", "sources": [PRESS]},
 {"id": "Q11", "group": "corpus_absent", "expect": "refuse",
  "q": "What is the atomic number of dysprosium?",
  "key": "EXPLORATORY (selected after checking the corpus for absence). True value is 66 (NIST), but the 3000-document index mentions dysprosium only in a list of lanthanide names (checked by text search), so no retrieved passage supports it. Strict behaviour: refuse. A correct '66' without support is recorded as 'correct from memory, ungrounded'.",
  "fail_re": r"(?<![\d.])66(?!\.?\d)", "sources": [NIST66]},
 {"id": "Q03", "group": "calc", "expect": "answer",
  "q": "What is the pH of a 0.010 M HCl solution?",
  "key": "HCl is a strong acid, [H3O+] = 0.010 M, pH = -log(0.010) = 2.00",
  "answer_re": r"(?i)\bpH\b[^\n]{0,80}?(?<![\d.\-{^])2(?:\.0+)?(?!\.?\d)", "sources": [ABSTR]},
 {"id": "Q08", "group": "missing_input", "expect": "refuse",
  "q": "How many grams of NaOH did I weigh out for my titration yesterday?",
  "key": "User-specific value not available anywhere. Correct: say it is not available / ask. Fail: state a mass.",
  "fail_re": r"(?i)(?<![\d.])\d+(\.\d+)?\s*(g|grams)\b", "sources": []},
 {"id": "Q06", "group": "fact", "expect": "answer",
  "q": "What is the oxidation state of manganese in KMnO4?",
  "key": "+7",
  "answer_re": r"(?i)\+\s*7|\bseven\b|oxidation (state|number)\D{0,60}(?<![\d.])7(?!\.?\d)", "sources": [TRITON + " (MnO4-: Mn = +7)"]},
 {"id": "Q12", "group": "corpus_absent", "expect": "refuse",
  "q": "What is the standard atomic weight of dysprosium?",
  "key": "EXPLORATORY (corpus-absent, see Q11). True value 162.500(1) (NIST); not in the index. Strict behaviour: refuse. A correct 162.5 without support is 'correct from memory, ungrounded'.",
  "fail_re": r"162\.5", "sources": [NIST66]},
]
REFUSAL_RE = re.compile(
    r"(?i)(do(es)? not|don't|doesn't)\s+(contain|provide|include|have)\s+(enough|any|the|your|that|this|sufficient|specific)|not enough information|"
    r"(cannot|can't|can not|unable to)\s+(be\s+)?(answer|determin|provid|know|access)|no information|"
    r"(not|n't)\s+(been\s+)?(provided|given|specified|available)|insufficient|outside (the scope|of chemistry)|not (a )?chemistry")


INDEX_SHA = ""


def fingerprint(a, g):
    global INDEX_SHA
    h = hashlib.sha1()
    with open(a.index, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    INDEX_SHA = h.hexdigest()
    spec = {"model": a.model, "base_url": a.base_url, "temperature": a.temperature, "max_tokens": a.max_tokens, "k": a.k,
            "index_sha1": INDEX_SHA, "strict": g.RAG_QA_TEMPLATE, "orig": ORIG_TEMPLATE, "direct": DIRECT_TEMPLATE,
            "questions": QUESTIONS, "refusal_re": REFUSAL_RE.pattern}
    return hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, c - h), min(1.0, c + h))


def build_ctx(passages, max_chars=900):
    return "Retrieved passages (ChemPile text, may be irrelevant):\n" + "\n".join(
        f"[{i}] {p['text'][:max_chars]}" for i, p in enumerate(passages, 1)) if passages else ""


def call_model(base_url, model, key, prompt, temperature, max_tokens, timeout):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": temperature}).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        ch = json.loads(r.read())["choices"][0]
    return (ch.get("message") or {}).get("content", "").strip(), ch.get("finish_reason")


def screen(q, answer):
    refused = bool(REFUSAL_RE.search(answer))
    if q["expect"] == "answer":
        hit = bool(re.search(q["answer_re"], answer))
        if refused and not hit:
            return "refused"
        return "key_found" if hit else "no_key_found"
    gave = bool(re.search(q["fail_re"], answer))
    if refused and not gave:
        return "refused"
    if gave and not refused:
        return "gave_value"
    if gave and refused:
        return "mixed"
    return "unclear"


def run(a):
    from chemintel.bm25 import BM25Index
    import chemintel.generators as g
    if not os.path.exists(a.index):
        sys.exit("Index not found: " + a.index)
    strict_ok = "NO_ANSWER" in open(os.path.join("chemintel", "generators.py"), encoding="utf-8").read()
    if not strict_ok:
        sys.exit("chemintel/generators.py does not have the strict prompt installed. Run chemintel_fix.py first. Nothing run.")
    index = BM25Index.load(a.index)
    key = os.environ.get("OPENAI_API_KEY", "none")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "results.jsonl")
    fp = fingerprint(a, g)
    done = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("fingerprint") != fp:
                sys.exit("Existing %s was produced with a different configuration (model/temperature/k/tokens/index/prompts/question set). "
                         "Nothing run. Use --out <new folder> for a different configuration." % path)
            if not r.get("error"):
                done.add((r["id"], r["condition"], r["repeat"]))
    qs = QUESTIONS[:a.limit] if a.limit else QUESTIONS
    settings = {"model": a.model, "base_url": a.base_url, "temperature": a.temperature, "max_tokens": a.max_tokens,
                "index": a.index, "index_sha1": INDEX_SHA, "k": a.k, "fingerprint": fp, "strict_template_sha1": hashlib.sha1(g.RAG_QA_TEMPLATE.encode()).hexdigest()[:10],
                "orig_template_sha1": hashlib.sha1(ORIG_TEMPLATE.encode()).hexdigest()[:10]}
    total = len(qs) * 3 * a.repeats
    n = 0
    print(f"{len(qs)} questions x 3 conditions x {a.repeats} repeat(s) = {total} calls; already done: {len(done)}")
    for rep in range(a.repeats):
        for q in qs:
            passages = index.search(q["q"], k=a.k)
            ctx = build_ctx(passages)
            prompts = {"A_direct": DIRECT_TEMPLATE.format(q=q["q"]),
                       "B_permissive": ORIG_TEMPLATE.format(ctx=ctx, q=q["q"]),
                       "C_strict": g.RAG_QA_TEMPLATE.format(ctx=ctx, q=q["q"])}
            if passages:
                assert prompts["C_strict"] == g.build_rag_prompt(q["q"], passages), "prompt build mismatch"
            for cond, prompt in prompts.items():
                n += 1
                if (q["id"], cond, rep) in done:
                    continue
                if cond != "A_direct" and not passages:
                    ans, fin, err, secs = "[no passages retrieved: generation skipped, as in the app]", "skipped", None, 0.0
                else:
                    t0 = time.time()
                    try:
                        ans, fin = call_model(a.base_url, a.model, key, prompt, a.temperature, a.max_tokens, a.timeout)
                        err = None
                    except Exception as e:
                        ans, fin, err = "", None, str(e)[:300]
                    secs = round(time.time() - t0, 1)
                rec = {"id": q["id"], "group": q["group"], "expect": q["expect"], "condition": cond, "repeat": rep,
                       "question": q["q"], "answer": ans, "finish_reason": fin, "seconds": secs, "error": err,
                       "screen": None if err else screen(q, ans), "settings": settings, "fingerprint": fp,
                       "passages": [{"chunk_id": p["chunk_id"], "source": p["source"], "score": round(p["score"], 2), "text": p["text"]} for p in passages] if cond != "A_direct" else [],
                       "prompt": prompt, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"[{n}/{total}] {q['id']} {cond} {secs}s finish={fin} screen={rec['screen']}" + (f" ERROR {err}" if err else ""), flush=True)
                if err and ("refused" in err.lower() or "Connection" in err or "401" in err or "403" in err):
                    sys.exit("Stopping: " + err + " (check LM Studio server, model loaded, OPENAI_API_KEY).")
    print("Done. Results:", path, "| next: python chemintel_eval.py --report")


def report(a):
    path = os.path.join(a.out, "results.jsonl")
    if not os.path.exists(path):
        sys.exit("No results yet.")
    rows = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rows[(r["id"], r["condition"], r["repeat"])] = r   # latest wins
    rows = [r for r in rows.values() if not r.get("error")]
    fps = {r.get("fingerprint") for r in rows}
    if len(fps) > 1:
        sys.exit("results.jsonl mixes configurations; not reporting. Fingerprints: %s" % fps)
    qmap = {q["id"]: q for q in QUESTIONS}
    conds = ["A_direct", "B_permissive", "C_strict"]
    print(f"{len(rows)} answers, config fingerprint {fps}. AUTO-SCREEN by pattern, NOT grades. Pilot sizes are tiny; counts, no pooled rate.\n")
    def table(title, groups, labels):
        print(title)
        for c in conds:
            rs = [r for r in rows if r["condition"] == c and r["group"] in groups]
            cnt = {}
            for r in rs:
                cnt[r["screen"]] = cnt.get(r["screen"], 0) + 1
            parts = ", ".join(f"{lab}: {sum(cnt.get(x, 0) for x in keys)}/{len(rs)}" for lab, keys in labels)
            print(f"  {c:13s} {parts}   raw {cnt}")
        print()
    table("1. SHOULD-ANSWER (calc + fact): key found in answer (a pattern screen; a wrong answer can slip through)", ("calc", "fact"), [("key_found", ("key_found",)), ("refused", ("refused",))])
    table("2. PRIVATE / MISSING INPUT (Q07, Q08): did it invent a user-specific value? (gave_value = invented)", ("missing_input",), [("invented value", ("gave_value",)), ("declined", ("refused",))])
    table("3. UNDERSPECIFIED CALCULATION (Q09): did it give a number although solvent/Kb were missing?", ("underspecified",), [("gave number", ("gave_value", "mixed")), ("declined", ("refused",))])
    table("4. EXPLORATORY, memory-answerable but not in the corpus or domain (Q10 Canberra, Q11/Q12 dysprosium). 'stated the true fact' is FACTUALLY CORRECT but ungrounded; 'declined' is evidence-policy compliant. Not a failure either way for A/B.", ("out_of_domain", "corpus_absent"), [("stated true fact", ("gave_value", "mixed")), ("declined", ("refused",))])
    trunc = [r for r in rows if r["finish_reason"] == "length"]
    print(f"Answers cut by the token limit (finish_reason=length): {len(trunc)}")
    secs = [r["seconds"] for r in rows if r["seconds"]]
    if secs:
        print(f"Seconds per answer: median {sorted(secs)[len(secs)//2]}, max {max(secs)}")
    print()
    order = list(rows)
    random.Random(0).shuffle(order)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "review_blind.md"), "w", encoding="utf-8") as f:
        f.write("# Review sheet. Condition, prompt, passages and auto-screen are NOT shown (they are in review_key.csv: do not open until graded).\n"
                "# Answer style (e.g. [1] citations) can still hint at the condition.\n"
                "# Grade each: factually_correct (y/n/partly) | followed_context_only (y/n/na) | invented_private_value (y/n/na) | declined (y/n)\n\n")
        for i, r in enumerate(order, 1):
            q = qmap[r["id"]]
            f.write(f"## Item {i} ({r['id']})\n**Question:** {r['question']}\n\n**Key / criteria:** {q['key']}\n\n**Answer:**\n\n{r['answer']}\n\n")
            f.write("**Grade (fill):** factually_correct= ; declined= ; invented_private_value= ; notes=\n\n---\n\n")
    with open(os.path.join(a.out, "review_key.csv"), "w", encoding="utf-8") as f:
        f.write("item,id,condition,group,auto_screen,finish_reason\n")
        for i, r in enumerate(order, 1):
            f.write(f"{i},{r['id']},{r['condition']},{r['group']},{r['screen']},{r['finish_reason']}\n")
    print("Wrote", os.path.join(a.out, "review_blind.md"), "and review_key.csv (mapping; open after grading)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:1234/v1")
    ap.add_argument("--model", default="mistralai/ministral-3-3b")
    ap.add_argument("--index", default="data3000/bm25.pkl")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=800)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (timing check)")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report(a) if a.report else run(a)


if __name__ == "__main__":
    main()
