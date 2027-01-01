"""Generate labeled fault cases from the mock plant."""
import json, random
import yaml
from plant import Plant, SHIFT, K

# Turn words into noisy readings (invented numbers)
RANGES = {
    ("motor_current", "normal"): (4.0, 6.5, "A"),
    ("motor_current", "high"):   (7.0, 12.0, "A"),
    ("motor_speed", "normal"):   (92, 100, "%"),
    ("motor_speed", "low"):      (20, 70, "%"),
    ("motor_speed", "zero"):     (0, 0, "%"),
    ("bcr_read_rate", "normal"): (96, 100, "%"),
    ("bcr_read_rate", "low"):    (40, 90, "%"),
}

def snapshot(rng):
    """Run the plant to a random minute and pick a running machine."""
    p = Plant(rng.randrange(10**9), breakdowns=False)
    target = rng.randint(20, SHIFT - 20)
    while True:
        while (m := p.needs_decision()):
            p.act(m, rng.randint(1, min(K, len(p.queues[m.stage]))))
        running = [m for m in p.machines if m.state == "run"]
        if p.t >= target and running:
            return p, rng.choice(running)
        p.tick()

def reading(name, value, rng):
    if (name, value) not in RANGES:
        return value
    low, high, unit = RANGES[(name, value)]
    return f"{rng.uniform(low, high):.1f} {unit}"

def make_case(spec, fault, rng):
    p, m = snapshot(rng)
    signals = {**spec["healthy"], **fault["signals"]}
    return {
        "machine": m.name,
        "minute": p.t,
        "signals": {k: reading(k, v, rng) for k, v in signals.items()},
        "label": fault["id"],
        "fix": fault["fix"],
    }

def write(path, n, seed, spec):
    rng = random.Random(seed)
    faults = spec["faults"]
    with open(path, "w") as f:
        for i in range(n):
            case = make_case(spec, faults[i % len(faults)], rng)
            f.write(json.dumps(case) + "\n")

if __name__ == "__main__":
    with open("data/faults.yaml") as f:
        spec = yaml.safe_load(f)
    write("data/train.jsonl", 1200, seed=1, spec=spec)
    write("data/test.jsonl", 300, seed=2, spec=spec)
