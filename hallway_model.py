"""
Hallway model: fear-driven vs. reward-driven learning
=====================================================

A Python version of the simulation used by hallway-simulator.html. It uses the
same random number generator and the same order of operations, so with the same
parameters and seed it gives the same numbers as the web page.

The task
--------
Each episode the agent walks a hallway toward a diamond. At every step it chooses
Advance (0), Check (1) or Escape (2). A ghost may spawn D cells behind it and
closes in faster than the agent walks. Being looked at slows the ghost to `cs`
cells per step. Reaching the diamond ends the episode with a reward that decays
with time; being caught gives -L; escaping is always worth 0.

The agent
---------
* Bayesian belief over the ghost's position (absent, or 1..D cells back),
  updated by a prediction step each turn and by Bayes' rule after a check.
* Across episodes, a Beta prior on the spawn rate, updated with the number of
  spawns seen.
* A learned "attack cost" (Vatk), updated only when caught. Anxiety is the
  believed chance the ghost is behind times this feared cost.
* Relief from a check = rho * drop in anxiety.
* Tabular TD learning over states (steps left, belief bin, known distance),
  softmax choice. Escape's value is fixed at 0. Advancing (and checking, if the
  ghost still moves while checked) gets a belief-based danger term.

Profiles (each differs from neurotypical by one setting)
--------------------------------------------------------
* inflated : prior mean on the spawn rate multiplied by priorMult (strength priorStrength)
* distrust : believes checks spot the ghost with probability thetaHat instead of theta
* sud      : learning rate aPlus for good surprises, aMinus for bad ones

Usage
-----
    python hallway_model.py                 # run defaults, print summary, write CSV
    python hallway_model.py --plot          # also save a figure (needs matplotlib)
    python hallway_model.py --sweep thetaHat 0.1 0.8 6   # parameter sweep

Only the standard library is needed to run the model; matplotlib is optional.
"""

import argparse
import csv
import math

# --------------------------------------------------------------------------
# Default parameters (same as the web page)
# --------------------------------------------------------------------------
DEFAULTS = dict(
    # Hallway and ghost
    K=5,            # steps to the diamond
    D=6,            # distance the ghost spawns behind
    speed=3,        # ghost speed (cells per step)
    cs=1,           # ghost speed while being checked
    h=0.06,         # spawn chance per step
    theta=0.8,      # true check accuracy
    R=10,           # diamond value
    kappa=0.95,     # diamond decay per step
    L=20,           # attack loss
    c=1,            # check cost
    maxT=20,        # step limit per episode
    # Learning (all profiles)
    alpha=0.15,     # learning rate
    beta=1.5,       # softmax choice consistency
    gamma=0.95,     # discount
    rho=0.15,       # relief weight
    wmb=1,          # weight on believed danger
    q0=0.6,         # starting value of advance/check (x diamond value)
    # Profile distortions
    priorMult=3, priorStrength=400,   # inflated prior
    thetaHat=0.4,                     # distrust of evidence
    aPlus=0.4, aMinus=0.03,           # inflated reward value
    # Simulation
    Etrain=400, N=30, seed=7,
)

PROFILES = [
    dict(id="control", name="Neurotypical"),
    dict(id="inflated", name="Inflated prior"),
    dict(id="distrust", name="Distrust of evidence"),
    dict(id="sud", name="Inflated reward value"),
]

KEYS = ["checks", "diamond", "attacked", "escaped", "reckless", "qadv", "hhat", "vatk", "anx"]

ADVANCE, CHECK, ESCAPE = 0, 1, 2
_M32 = 0xFFFFFFFF


# --------------------------------------------------------------------------
# Random numbers: mulberry32, identical to the JavaScript version
# --------------------------------------------------------------------------
def mulberry32(seed):
    state = [seed & _M32]

    def rng():
        a = (state[0] + 0x6D2B79F5) & _M32
        state[0] = a
        t = ((a ^ (a >> 15)) * (1 | a)) & _M32
        t = ((t + (((t ^ (t >> 7)) * (61 | t)) & _M32)) & _M32) ^ t
        return ((t ^ (t >> 14)) & _M32) / 4294967296

    return rng


# --------------------------------------------------------------------------
# Profiles
# --------------------------------------------------------------------------
def agent_config(pid, P):
    cfg = dict(priorMean=max(0.005, P["h"]), priorStrength=20,
               thetaHat=P["theta"], aPlus=P["alpha"], aMinus=P["alpha"])
    if pid == "inflated":
        cfg["priorMean"] = min(0.95, max(0.005, P["h"]) * P["priorMult"])
        cfg["priorStrength"] = P["priorStrength"]
    if pid == "distrust":
        cfg["thetaHat"] = P["thetaHat"]
    if pid == "sud":
        cfg["aPlus"] = P["aPlus"]
        cfg["aMinus"] = P["aMinus"]
    return cfg


# --------------------------------------------------------------------------
# Belief helpers
# bel[0] = P(no ghost), bel[d] = P(ghost d cells behind), d = 1..D
# --------------------------------------------------------------------------
def known_dist(bel):
    for d in range(1, len(bel)):
        if bel[d] > 0.95:
            return d
    return 0


def mass_le(bel, x):
    m = 0.0
    for d in range(1, len(bel)):
        if d > x:
            break
        m += bel[d]
    return m


def normalize(bel):
    s = 0.0
    for v in bel:
        s += v
    if s > 0:
        for i in range(len(bel)):
            bel[i] /= s
    else:
        for i in range(len(bel)):
            bel[i] = 0.0
        bel[0] = 1.0


def shift_belief(bel, sh):
    D = len(bel) - 1
    nb = [0.0] * (D + 1)
    nb[0] = bel[0]
    for d in range(1, D + 1):
        nd = d - sh
        if nd >= 1:
            nb[nd] += bel[d]
    bel[:] = nb
    normalize(bel)


def state_index(bel, k, P):
    p = 1 - bel[0]
    b = 0 if p < 0.1 else (1 if p < 0.3 else 2)
    return ((k - 1) * 3 + b) * (P["D"] + 1) + known_dist(bel)


def softmax_pick(q, beta, rng):
    m = max(q[0], q[1], q[2])
    w = [math.exp(beta * (q[0] - m)), math.exp(beta * (q[1] - m)), math.exp(beta * (q[2] - m))]
    u = rng() * (w[0] + w[1] + w[2])
    for i in range(3):
        u -= w[i]
        if u <= 0:
            return i
    return 2


# --------------------------------------------------------------------------
# One episode
# --------------------------------------------------------------------------
def run_episode(ag, cfg, P, rE, rA, frames=None):
    K, D, sp = P["K"], P["D"], P["speed"]
    h, R = P["h"], P["R"]
    bel = [0.0] * (D + 1)
    bel[0] = 1.0
    h_hat = ag["a"] / (ag["a"] + ag["b"])
    pos = md = t = checks = reckless = spawns = opp = 0
    done, outcome, anx_sum = False, "timeout", 0.0
    Q = ag["Q"]

    while not done:
        # Ghost may spawn; the agent's prediction step mirrors this.
        if md == 0:
            opp += 1
            if rE() < h:
                md = D
                spawns += 1
        pm = bel[0] * h_hat
        bel[0] -= pm
        bel[D] += pm

        k = K - pos
        s = state_index(bel, k, P)
        pC = [mass_le(bel, sp - 1) if k > 1 else 0,
              mass_le(bel, P["cs"]) if P["cs"] > 0 else 0,
              0]
        cost = -ag["Vatk"]
        p_now = 1 - bel[0]
        anx = p_now * cost
        anx_sum += anx
        qraw = [Q[s * 3], Q[s * 3 + 1], 0]  # escaping is always worth exactly 0
        qn = [qraw[a] + P["wmb"] * pC[a] * ag["Vatk"] for a in range(3)]
        a = softmax_pick(qn, P["beta"], rA)

        kd = known_dist(bel)
        if a == ADVANCE and kd > 0 and kd - (k - 1) * (sp - 1) <= 0:
            reckless += 1  # unwinnable race

        r, seen, caught, relief = 0.0, None, False, 0.0
        if a == ESCAPE:
            done, outcome = True, "escaped"
        else:
            if a == CHECK:
                checks += 1
                r -= P["c"]
                before = 1 - bel[0]
                if md > 0 and rE() < P["theta"]:
                    bel = [0.0] * (D + 1)
                    bel[md] = 1.0
                    seen = md
                else:
                    seen = 0
                    for d in range(1, D + 1):
                        bel[d] *= (1 - cfg["thetaHat"])
                    normalize(bel)
                after = 1 - bel[0]
                relief = P["rho"] * max(0.0, (before - after) * cost)
                r += relief
            shrink = sp - 1 if a == ADVANCE else (P["cs"] if a == CHECK else sp)
            if a == ADVANCE:
                pos += 1
            if a == ADVANCE and pos >= K:
                r += R * math.pow(P["kappa"], t)
                done, outcome = True, "diamond"
            else:
                if md > 0:
                    md -= shrink
                    if md <= 0:
                        md, caught = 0, True
                        r -= P["L"]
                        done, outcome = True, "attacked"
                if not done:
                    shift_belief(bel, shrink)
        t += 1
        if not done and t >= P["maxT"]:
            done, outcome = True, "timeout"

        # TD update (asymmetric learning rates for the reward profile)
        target = r
        if not done:
            s2 = state_index(bel, K - pos, P)
            target += P["gamma"] * max(Q[s2 * 3], Q[s2 * 3 + 1], 0)
        qi = s * 3 + a
        dl = target - Q[qi]
        lr = cfg["aPlus"] if dl > 0 else cfg["aMinus"]
        Q[qi] += lr * dl

        if frames is not None:
            frames.append(dict(t=t, pos=pos, ghost=md, action=a, seen=seen, belief_before=p_now,
                               anxiety=anx, values=qn, reward=r, relief=relief, delta=dl,
                               lr=lr, outcome=outcome if done else None))

    if outcome == "attacked":
        dl = -P["L"] - ag["Vatk"]
        ag["Vatk"] += (cfg["aPlus"] if dl > 0 else cfg["aMinus"]) * dl
    ag["a"] += spawns
    ag["b"] += opp - spawns
    return dict(checks=checks, reckless=reckless, outcome=outcome, anx=anx_sum / max(1, t))


# --------------------------------------------------------------------------
# Full simulation
# --------------------------------------------------------------------------
def simulate(P):
    """Returns {profile_id: {"mean": {key: [E values]}, "ind": {key: [[E values] per individual]}}}."""
    E, N = P["Etrain"], P["N"]
    nS = P["K"] * 3 * (P["D"] + 1)
    start_idx = ((P["K"] - 1) * 3) * (P["D"] + 1)
    out = {}
    for pi, prof in enumerate(PROFILES):
        cfg = agent_config(prof["id"], P)
        mean = {k: [0.0] * E for k in KEYS}
        ind = {k: [] for k in KEYS}
        for n in range(N):
            rE = mulberry32(P["seed"] * 1000 + n * 7919 + 1)
            rA = mulberry32(P["seed"] * 3001 + n * 104729 + pi * 17 + 5)
            ag = dict(a=cfg["priorMean"] * cfg["priorStrength"],
                      b=(1 - cfg["priorMean"]) * cfg["priorStrength"],
                      Q=[P["q0"] * P["R"]] * (nS * 3),
                      Vatk=-0.25 * P["L"])
            rows = {k: [0.0] * E for k in KEYS}
            for e in range(E):
                ep = run_episode(ag, cfg, P, rE, rA)
                oc = "escaped" if ep["outcome"] == "timeout" else ep["outcome"]
                v = dict(checks=ep["checks"], diamond=float(oc == "diamond"),
                         attacked=float(oc == "attacked"), escaped=float(oc == "escaped"),
                         reckless=ep["reckless"], qadv=ag["Q"][start_idx * 3],
                         hhat=ag["a"] / (ag["a"] + ag["b"]), vatk=ag["Vatk"], anx=ep["anx"])
                for k in KEYS:
                    mean[k][e] += v[k]
                    rows[k][e] = v[k]
            for k in KEYS:
                ind[k].append(rows[k])
        for k in KEYS:
            mean[k] = [x / N for x in mean[k]]
        out[prof["id"]] = dict(mean=mean, ind=ind)
    return out


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def window_stats(ind_rows, start, end):
    """Mean and 95% interval across individuals of each individual's average over [start, end)."""
    vals = [sum(row[start:end]) / (end - start) for row in ind_rows]
    n = len(vals)
    m = sum(vals) / n
    var = sum((v - m) ** 2 for v in vals) / (n - 1) if n > 1 else 0.0
    return m, 1.96 * math.sqrt(var / n)


def print_summary(sim, P):
    E = P["Etrain"]
    w = min(50, E)
    print(f"{'Profile':<24}{'checks early -> late':<24}{'diamond late':<16}{'caught late':<15}"
          f"{'belief(spawn)':<16}attack cost")
    for prof in PROFILES:
        r = sim[prof["id"]]
        mean = r["mean"]
        ce = sum(mean["checks"][:w]) / w
        cl, cl_ci = window_stats(r["ind"]["checks"], E - w, E)
        dl, _ = window_stats(r["ind"]["diamond"], E - w, E)
        al, _ = window_stats(r["ind"]["attacked"], E - w, E)
        print(f"{prof['name']:<24}{f'{ce:.2f} -> {cl:.2f} (±{cl_ci:.2f})':<24}"
              f"{f'{round(dl * 100)}%':<16}{f'{round(al * 100)}%':<15}"
              f"{mean['hhat'][-1]:<16.3f}{mean['vatk'][-1]:.1f}")


def write_csv(sim, P, path="hallway-results.csv"):
    with open(path, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["episode", "profile"] + KEYS)
        for e in range(P["Etrain"]):
            for prof in PROFILES:
                mean = sim[prof["id"]]["mean"]
                wr.writerow([e + 1, prof["id"]] + [f"{mean[k][e]:.5f}" for k in KEYS])
    print(f"\nWrote {path}")


# --------------------------------------------------------------------------
# Plotting (optional, needs matplotlib)
# --------------------------------------------------------------------------
CHART_TITLES = dict(
    checks="Checks per episode", diamond="Reached the diamond", attacked="Caught by the ghost",
    reckless="Unwinnable races per episode", qadv="Learned value of advancing",
    hhat="Believed spawn chance", vatk="Learned cost of an attack", anx="Average anxiety per step")
COLORS = dict(control="#2A7A77", inflated="#B4761A", distrust="#6A4D9F", sud="#B53A5C")


def _smooth(x, w):
    h = w // 2
    n = len(x)
    cs = [0.0]
    for v in x:
        cs.append(cs[-1] + v)
    return [(cs[min(n - 1, i + h) + 1] - cs[max(0, i - h)]) / (min(n - 1, i + h) - max(0, i - h) + 1)
            for i in range(n)]


def plot(sim, P, path="hallway-results.png"):
    import matplotlib.pyplot as plt
    E = P["Etrain"]
    win = max(1, round(E / 40))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    xs = list(range(1, E + 1))
    for ax, key in zip(axes.flat, CHART_TITLES):
        for prof in PROFILES:
            rows = [_smooth(row, win) for row in sim[prof["id"]]["ind"][key]]
            n = len(rows)
            m = [sum(col) / n for col in zip(*rows)]
            sd = [math.sqrt(sum((v - mu) ** 2 for v in col) / (n - 1)) if n > 1 else 0
                  for col, mu in zip(zip(*rows), m)]
            ci = [1.96 * s / math.sqrt(n) for s in sd]
            col = COLORS[prof["id"]]
            ax.plot(xs, m, color=col, lw=1.8, label=prof["name"])
            ax.fill_between(xs, [a - b for a, b in zip(m, ci)], [a + b for a, b in zip(m, ci)],
                            color=col, alpha=0.15, lw=0)
        ax.set_title(CHART_TITLES[key], fontsize=11)
        ax.set_xlabel("episode")
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


# --------------------------------------------------------------------------
# Parameter sweep
# --------------------------------------------------------------------------
INTEGER_PARAMS = {"K", "D", "speed", "cs", "maxT", "Etrain", "N", "seed"}


def sweep(P, key, lo, hi, points=6, measures=("checks", "diamond", "attacked", "escaped")):
    """Runs the simulation at `points` values of `key`; returns rows of
    (value, profile, measure, mean over last 50 episodes, 95% interval)."""
    xs = [lo + (hi - lo) * i / (points - 1) for i in range(points)]
    if key in INTEGER_PARAMS:
        xs = sorted(set(round(x) for x in xs))
    E = P["Etrain"]
    w = min(50, E)
    rows = []
    for x in xs:
        sim = simulate(dict(P, **{key: x}))
        for prof in PROFILES:
            for m in measures:
                mu, ci = window_stats(sim[prof["id"]]["ind"][m], E - w, E)
                rows.append((x, prof["id"], m, mu, ci))
        print(f"  {key} = {x:g} done")
    return rows


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Hallway model of fear- and reward-driven learning")
    ap.add_argument("--episodes", type=int, default=DEFAULTS["Etrain"])
    ap.add_argument("--individuals", type=int, default=DEFAULTS["N"])
    ap.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    ap.add_argument("--set", nargs=2, action="append", metavar=("PARAM", "VALUE"), default=[],
                    help="override any parameter, e.g. --set thetaHat 0.2")
    ap.add_argument("--plot", action="store_true", help="save hallway-results.png (needs matplotlib)")
    ap.add_argument("--sweep", nargs=4, metavar=("PARAM", "FROM", "TO", "POINTS"),
                    help="run a parameter sweep and write hallway-sweep.csv")
    args = ap.parse_args()

    P = dict(DEFAULTS, Etrain=args.episodes, N=args.individuals, seed=args.seed)
    for k, v in args.set:
        if k not in P:
            ap.error(f"unknown parameter {k}")
        P[k] = int(v) if k in INTEGER_PARAMS else float(v)

    if args.sweep:
        key, lo, hi, pts = args.sweep
        rows = sweep(P, key, float(lo), float(hi), int(pts))
        with open("hallway-sweep.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow([key, "profile", "measure", "mean_last50", "ci95"])
            wr.writerows(rows)
        print("Wrote hallway-sweep.csv")
    else:
        sim = simulate(P)
        print_summary(sim, P)
        write_csv(sim, P)
        if args.plot:
            plot(sim, P)
