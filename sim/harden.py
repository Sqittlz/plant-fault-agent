"""Make the hard sets: hide signals at random and add an operator note."""
import json, random

# Notes 1-2 of each fault are used for training, 3-4 only for testing.
NOTES = {
    "conveyor_jam": [
        "Motor sounds like it's straining.", "Part wedged against the guide rail.",
        "Belt is barely creeping and smells hot.", "Something is stuck and the drive is laboring."],
    "photoeye_dirty": [
        "Belt runs fine but the eye stays lit with nothing there.", "Lens has a film on it.",
        "Motor sounds normal, sensor is covered in dust.", "Nothing in front of the eye, yet it reads blocked."],
    "communication_error": [
        "HMI values are frozen.", "Link light on the switch port is dark.",
        "Screen shows stale data from this station.", "Someone bumped the network cable earlier."],
    "sensor_fault": [
        "Sensor light never changes when parts pass.", "Waved a hand at the sensor, no response.",
        "Input bit stays the same no matter what.", "Prox didn't react when the part arrived."],
    "vfd_fault": [
        "Drive display shows factory defaults.", "Drive was swapped last shift and won't run.",
        "Keypad settings look wiped.", "Drive forgot its setup after the power blip."],
    "bcr_read_failure": [
        "Scanner keeps missing labels.", "Parts go by without being identified.",
        "Reader light flashes red on most parts.", "Operator is keying in IDs by hand."],
}
HIDE_PROBABILITY = 0.5  # same for every fault, so missing values don't reveal the label

def harden(src, dst, notes, seed):
    rng = random.Random(seed)
    with open(src) as f, open(dst, "w") as out:
        for line in f:
            case = json.loads(line)
            signals = case["signals"]
            for name in list(signals):
                if rng.random() >= HIDE_PROBABILITY:
                    signals[name] = "unavailable"
            signals["operator_note"] = rng.choice(NOTES[case["label"]][notes])
            out.write(json.dumps(case) + "\n")

if __name__ == "__main__":
    harden("data/train.jsonl", "data/train_hard.jsonl", slice(0, 2), 3)
    harden("data/test.jsonl", "data/test_hard.jsonl", slice(2, 4), 4)
