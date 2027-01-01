import json, sys, time
from collections import Counter

LABELS = ["conveyor_jam", "photoeye_dirty", "communication_error",
          "sensor_fault", "vfd_fault", "bcr_read_failure"]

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

def load_llm(name="Qwen/Qwen2.5-1.5B-Instruct"):
    from transformers import pipeline
    pipe = pipeline("text-generation", model=name, device_map="auto")
    system = ("Diagnose the plant fault. Reply with exactly one of: "
              + ", ".join(LABELS))
    def predict(signals):
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(signals)}]
        out = pipe(messages, max_new_tokens=15, do_sample=False)
        reply = out[0]["generated_text"][-1]["content"].lower()
        found = [l for l in LABELS if l in reply]
        return found[0] if len(found) == 1 else "invalid"
    return predict

if __name__ == "__main__":
    predict = rules if sys.argv[1] == "rules" else load_llm()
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
