"""Mock plant floor: cut -> process -> inspect, two machines each, one maintenance tech.
One time step = one minute. All numbers are invented."""
import random

STAGES = ["cut", "process", "inspect"]
PROC_TIME = [4, 7, 3]                      # base minutes per stage
SHIFT, BUFFER, K, CHANGEOVER = 480, 8, 5, 3
REPAIR, PM = 30, 10                        # breakdown repair vs preventive maintenance

class Job:
    def __init__(self, now, rng):
        self.product = rng.randrange(3)
        self.rush = rng.random() < 0.1
        self.due = now + (40 if self.rush else rng.randint(60, 150))
        self.arrived = now                 # arrival at current queue

class Machine:
    def __init__(self, stage, idx):
        self.stage, self.name = stage, f"{STAGES[stage]}-{idx+1}"
        self.job, self.left, self.wear, self.setup = None, 0, 0.0, None
        self.state = "idle"                # idle, run, down, repair, pm

class Plant:
    def __init__(self, seed=0, breakdowns=True):
        self.rng = random.Random(seed)
        self.breakdowns = breakdowns
        self.t = 0
        self.machines = [Machine(s, i) for s in range(3) for i in range(2)]
        self.queues = [[Job(0, self.rng) for _ in range(4)], [], []]
        self.shipped = self.on_time = self.scrap = self.downtime = 0
        self.waiting = set()               # machines told to wait this minute

    def tech_free(self):
        return not any(m.state in ("repair", "pm") for m in self.machines)

    def space_ahead(self, stage):
        if stage == 2:
            return True
        busy = sum(m.job is not None for m in self.machines if m.stage == stage)
        return len(self.queues[stage + 1]) + busy < BUFFER

    def needs_decision(self):
        """First idle machine that can start a job, else None."""
        for m in self.machines:
            if (m.state == "idle" and m not in self.waiting
                    and self.queues[m.stage] and self.space_ahead(m.stage)):
                return m
        return None

    def act(self, m, action):
        """0 = wait, 1..K = start that queue slot, K+1 = preventive maintenance."""
        if action == 0:
            self.waiting.add(m)
        elif action == K + 1:
            m.state, m.left = "pm", PM
        else:
            job = self.queues[m.stage].pop(action - 1)
            change = CHANGEOVER if m.setup not in (None, job.product) else 0
            m.job, m.setup, m.state = job, job.product, "run"
            m.left = PROC_TIME[m.stage] + change

    def valid_actions(self, m):
        n = min(K, len(self.queues[m.stage]))
        return [True] + [i < n for i in range(K)] + [self.tech_free() and m.wear > 0.2]

    def tick(self):
        """Advance one minute and return the reward for it."""
        reward = 0.0
        self.t += 1
        self.waiting.clear()
        if len(self.queues[0]) < 2 * BUFFER and self.rng.random() < 0.25:
            self.queues[0].append(Job(self.t, self.rng))
        for m in self.machines:
            if m.state == "down" and self.tech_free():
                m.state, m.left = "repair", REPAIR
            if m.state in ("down", "repair", "pm"):
                self.downtime += 1
                reward -= 0.02
            if m.state == "run":
                m.wear = min(1.0, m.wear + 0.004)
                if self.breakdowns and self.rng.random() < 0.02 * m.wear ** 2:
                    m.state = "down"       # job stays on the machine, restarts after repair
                    continue
            if m.state in ("run", "repair", "pm"):
                m.left -= 1
                if m.left > 0:
                    continue
                if m.state == "run":
                    reward += self.finish(m)
                else:
                    m.wear = 0.0
                    m.state = "run" if m.job else "idle"
                    if m.job:
                        m.left = PROC_TIME[m.stage]
        reward -= 0.002 * sum(len(q) for q in self.queues)   # work in progress
        late = sum(j.due < self.t for q in self.queues for j in q)
        return reward - 0.005 * late

    def finish(self, m):
        job, m.job, m.state = m.job, None, "idle"
        if m.stage < 2:
            job.arrived = self.t
            self.queues[m.stage + 1].append(job)
            return 0.1
        if self.rng.random() < 0.02 + 0.10 * m.wear:         # simplification: scrap found here
            self.scrap += 1
            return -0.5
        self.shipped += 1
        on_time = self.t <= job.due
        self.on_time += on_time
        return (2.0 if job.rush else 1.0) * (1.0 if on_time else 0.3)

    def kpis(self):
        return {"shipped": self.shipped, "on_time_%": 100 * self.on_time / max(1, self.shipped),
                "scrap": self.scrap, "downtime_min": self.downtime}
