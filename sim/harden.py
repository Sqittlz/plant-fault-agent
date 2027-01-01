import json, random

# fault: (signals to hide, notes). Notes 1-2 are for training, 3-4 for testing.
CLUES = {
 "conveyor_jam": (["motor_current", "motor_speed"], [
   "Motor sounds like it's straining.", "Part wedged against the guide rail.",
   "Belt is barely creeping and smells hot.", "Something is stuck and the drive is laboring."]),
 "photoeye_dirty": (["motor_current", "motor_speed"], [
   "Belt runs fine but the eye stays lit with nothing there.", "Lens has a film on it.",
   "Motor sounds normal, sensor is covered in dust.", "Nothing in front of the eye, yet it reads blocked."]),
 "communication_error": (["network_link", "heartbeat"], [
   "HMI values are frozen.", "Link light on the switch port is dark.",
   "Screen shows stale data from this station.", "Someone bumped the network cable earlier."]),
 "sensor_fault": (["photoeye"], [
   "Sensor light never changes when parts pass.", "Waved a hand at the sensor, no response.",
   "Input bit stays the same no matter what.", "Prox didn't react when the part arrived."]),
 "vfd_fault": (["vfd_params"], [
   "Drive display shows factory defaults.", "Drive was swapped last shift and won't run.",
   "Keypad settings look wiped.", "Drive forgot its setup after the power blip."]),
 "bcr_read_failure": (["bcr_read_rate", "product_id"], [
   "Scanner keeps missing labels.", "Parts go by without being identified.",
   "Reader light flashes red on most parts.", "Operator is keying in IDs by hand."]),
}

def harden(src, dst, notes, seed):
    rng = random.Random(seed)
    with open(src) as f, open(dst, "w") as out:
        for line in f:
            case = json.loads(line)
            hidden, options = CLUES[case["label"]]
            for name in hidden:
                case["signals"][name] = "unavailable"
            case["signals"]["operator_note"] = rng.choice(options[notes])
            out.write(json.dumps(case) + "\n")

harden("data/train.jsonl", "data/train_hard.jsonl", slice(0, 2), 3)
harden("data/test.jsonl", "data/test_hard.jsonl", slice(2, 4), 4)
