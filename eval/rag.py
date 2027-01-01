"""Pick manual sections for a case. K=6 supplies the whole manual, ordered by similarity."""
import json, re
from sentence_transformers import SentenceTransformer, util

K = 6  # the manual has six sections; lower this to test real retrieval

sections = re.split(r"(?m)^## ", open("manual/manual.md").read())[1:]
embedder = SentenceTransformer("all-MiniLM-L6-v2")
index = embedder.encode(sections)

def retrieve(signals, k=K):
    query = json.dumps({a: b for a, b in signals.items() if b != "unavailable"})
    hits = util.semantic_search(embedder.encode([query]), index, top_k=k)[0]
    return "\n".join(sections[h["corpus_id"]] for h in hits)
