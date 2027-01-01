"""Score a method on a test file: python eval/score.py {rules,llm,rag,ft} [path]"""
import json, sys, time
from collections import Counter

LABELS = ["conveyor_jam", "photoeye_dirty", "communication_error",
          "sensor_fault", "vfd_fault", "bcr_read_failure"]
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = "Diagnose the plant fault. Reply with exactly one of: " + ", ".join(LABELS)

def num(text):
    return 0.0 if text == "unavailable" else float(text.split()[0])

def rules(s):
    if s["vfd_params"] == "lost": return "vfd_fault"
    if s["network_link"] == "down": return "communication_error"
    if s["bcr_read_rate"] != "unavailable" and num(s["bcr_read_rate"]) < 93: return "bcr_read_failure"
    if s["photoeye"] == "no_change": return "sensor_fault"
    if s["photoeye"] == "blocked":
        return "conveyor_jam" if num(s["motor_current"]) > 6.75 else "photoeye_dirty"
    return "invalid"

def load_llm(name=BASE_MODEL, use_manual=False):
    from transformers import pipeline
    if use_manual:
        from rag import retrieve
    pipe = pipeline("text-generation", model=name, device_map="auto")
    def predict(signals):
        system = SYSTEM
        if use_manual:
            system += "\nManual:\n" + retrieve(signals)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(signals)}]
        out = pipe(messages, max_new_tokens=15, do_sample=False)
        reply = out[0]["generated_text"][-1]["content"].lower()
        found = [l for l in LABELS if l in reply]
        return found[0] if len(found) == 1 else "invalid"
    return predict

def load_method(method):
    if method == "rules": return rules
    if method == "llm": return load_llm()
    if method == "rag": return load_llm(use_manual=True)
    if method == "ft": return load_llm("lora_out", use_manual=True)
    sys.exit("method must be rules, llm, rag or ft")

if __name__ == "__main__":
    predict = load_method(sys.argv[1])
    path = sys.argv[2] if len(sys.argv) > 2 else "data/test.jsonl"
    with open(path) as f:
        cases = [json.loads(line) for line in f]
    start = time.time()
    preds = [predict(c["signals"]) for c in cases]
    secs = (time.time() - start) / len(cases)
    correct = Counter(c["label"] for c, p in zip(cases, preds) if c["label"] == p)
    total = Counter(c["label"] for c in cases)
    print(f"accuracy: {sum(correct.values()) / len(cases):.1%}")
    print(f"invalid answers: {preds.count('invalid')}")
    print(f"seconds per case: {secs:.3f}")
    for label in LABELS:
        print(f"  {label}: {correct[label]}/{total[label]}")
