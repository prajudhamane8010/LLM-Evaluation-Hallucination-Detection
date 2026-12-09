import re
from collections import Counter

STOPWORDS = set("""a an the is are was were be been being to of in on for with and or but if then than this that these those it its as at by from into about what who when where why how do does did can could should would will may might we you they he she i their your our""".split())

def tokens(text):
    return [w for w in re.findall(r"[a-zA-Z0-9']+", (text or "").lower()) if w not in STOPWORDS]

def overlap_score(a, b):
    ta, tb = set(tokens(a)), set(tokens(b))
    if not ta or not tb:
        return 0
    precision = len(ta & tb) / len(tb)
    recall = len(ta & tb) / len(ta)
    if precision + recall == 0:
        return 0
    return round(200 * precision * recall / (precision + recall))

def evaluate_answer(question, context, answer):
    relevance = overlap_score(question, answer)
    if context.strip():
        faithfulness = overlap_score(context, answer)
        grounded = faithfulness >= 25
        unsupported = sorted(set(tokens(answer)) - set(tokens(context)))[:12]
        if faithfulness >= 60:
            risk = "Low"
        elif faithfulness >= 30:
            risk = "Medium"
        else:
            risk = "High"
        explanation = (
            f"The answer has a relevance score of {relevance}/100. "
            f"Its lexical overlap with the supplied context is {faithfulness}/100. "
            "Review highlighted terms and the original sources before trusting the answer."
        )
    else:
        faithfulness = None
        grounded = False
        unsupported = []
        risk = "Unknown"
        explanation = (
            f"The answer has a relevance score of {relevance}/100. "
            "No reference context was provided, so grounding and faithfulness cannot be assessed."
        )
    return {
        "question": question, "answer": answer, "relevance": relevance,
        "faithfulness": faithfulness, "grounded": grounded, "risk": risk,
        "unsupported": unsupported, "explanation": explanation
    }
