"""Tiny character-level GPT that keeps learning from taught examples."""
import os, random, sys
import numpy as np

rng = np.random.default_rng(0); random.seed(0)
BLOCK, DIM, DATA_FILE, MODEL_FILE = 64, 96, "lessons.tsv", "tiny_gpt.npz"
CHARS = "\n" + "".join(chr(i) for i in range(32, 127))
SEED = [("hello", "Hi! What do you need?"), ("hi", "Hi! What do you need?"),
        ("what is your name", "I am TinyGPT."), ("who are you", "I am TinyGPT."),
        ("what is an esp32", "A cheap microcontroller with Wi-Fi."),
        ("my motor is not spinning", "Check power, ground and pins."),
        ("thanks", "You're welcome."), ("bye", "Goodbye.")]

def encode(s): return [CHARS.index(c) for c in s if c in CHARS]
def fmt(q, a=""): return f"\nQ: {q.lower().strip()}\nA: {a}"

class GPT:
    """One transformer block with hand-written backpropagation."""
    def __init__(s):
        V, D = len(CHARS), DIM
        r = lambda *n: rng.normal(0, 0.08, n)
        s.p = dict(E=r(V,D), P=r(BLOCK,D), Q=r(D,D), K=r(D,D), Val=r(D,D), O=r(D,D),
                   W1=r(D,4*D), b1=np.zeros(4*D), W2=r(4*D,D), b2=np.zeros(D), U=r(D,V), bu=np.zeros(V))
        s.m = {k: 0 for k in s.p}; s.v = {k: 0 for k in s.p}; s.t = 0

    def forward(s, i):
        p, T = s.p, i.shape[1]
        x = p["E"][i] + p["P"][:T]
        q, k, v = x @ p["Q"], x @ p["K"], x @ p["Val"]
        S = q @ k.swapaxes(1,2) / DIM**0.5 + np.triu(np.full((T,T), -1e9), 1)
        A = np.exp(S - S.max(-1, keepdims=True)); A /= A.sum(-1, keepdims=True)
        o = A @ v
        h = x + o @ p["O"]
        f = np.maximum(h @ p["W1"] + p["b1"], 0)
        y = h + f @ p["W2"] + p["b2"]
        return y @ p["U"] + p["bu"], (i, x, q, k, v, A, o, h, f, y)

    def step(s, i, target, lr):
        p, g = s.p, {}
        z, (i, x, q, k, v, A, o, h, f, y) = s.forward(i)
        pr = np.exp(z - z.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        picked = np.take_along_axis(pr, target[..., None], -1)
        loss = -np.log(picked + 1e-12).mean()
        np.put_along_axis(pr, target[..., None], picked - 1, -1)
        dz = pr / target.size
        flat = lambda a, b: a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])
        T_ = lambda a: a.swapaxes(1,2)
        g["U"], g["bu"] = flat(y, dz), dz.sum((0,1))
        dy = dz @ p["U"].T
        g["W2"], g["b2"] = flat(f, dy), dy.sum((0,1))
        df = (dy @ p["W2"].T) * (f > 0)
        g["W1"], g["b1"] = flat(h, df), df.sum((0,1))
        dh = dy + df @ p["W1"].T
        g["O"] = flat(o, dh)
        do = dh @ p["O"].T
        dv, dA = T_(A) @ do, do @ T_(v)
        dS = A * (dA - (dA * A).sum(-1, keepdims=True)) / DIM**0.5
        dq, dk = dS @ k, T_(dS) @ q
        g["Q"], g["K"], g["Val"] = flat(x, dq), flat(x, dk), flat(x, dv)
        dx = dh + dq @ p["Q"].T + dk @ p["K"].T + dv @ p["Val"].T
        g["E"] = np.zeros_like(p["E"]); np.add.at(g["E"], i, dx)
        g["P"] = np.zeros_like(p["P"]); g["P"][:i.shape[1]] = dx.sum(0)
        s.t += 1
        for n in p:  # Adam optimizer
            s.m[n] = 0.9*s.m[n] + 0.1*g[n]; s.v[n] = 0.99*s.v[n] + 0.01*g[n]**2
            p[n] -= lr * (s.m[n]/(1-0.9**s.t)) / (np.sqrt(s.v[n]/(1-0.99**s.t)) + 1e-8)
        return loss

def lessons():
    extra = []
    if os.path.exists(DATA_FILE):
        extra = [tuple(l.rstrip("\n").split("\t", 1)) for l in open(DATA_FILE) if "\t" in l]
    return SEED + extra

def train(model, steps):
    pairs = lessons()
    for step in range(steps):
        batch = []
        for _ in range(32):
            ids = encode("".join(fmt(*p) + "\n" for p in random.sample(pairs, 3)))
            start = random.randrange(max(1, len(ids) - BLOCK))
            chunk = ids[start:start + BLOCK + 1]
            batch.append(chunk + [0] * (BLOCK + 1 - len(chunk)))
        b = np.array(batch)
        loss = model.step(b[:, :-1], b[:, 1:], 3e-3)
    np.savez(MODEL_FILE, **model.p)
    return float(loss)

def reply(model, q):
    ids, out = encode(fmt(q)), ""
    for _ in range(60):
        n = int(model.forward(np.array([ids[-BLOCK:]]))[0][0, -1].argmax())
        if n == 0: break
        ids.append(n); out += CHARS[n]
    return out

if __name__ == "__main__":
    model = GPT()
    if os.path.exists(MODEL_FILE):
        model.p = dict(np.load(MODEL_FILE))
    else:
        print("Training... loss", round(train(model, 3000), 3))
    if "--test" in sys.argv:
        for q in ["hello", "what is your name", "what is an esp32", "whats ur name", "why is the sky blue"]:
            print(repr(q), "->", reply(model, q))
    else:
        print("Commands: /teach question | answer, /quit")
        while (t := input("You: ").strip()) != "/quit":
            if t.startswith("/teach ") and "|" in t:
                q, a = (x.strip().replace("\t", " ") for x in t[7:].split("|", 1))
                with open(DATA_FILE, "a") as f: f.write(f"{q}\t{a}\n")
                print("Learning... loss", round(train(model, 1000), 3))
            else:
                print("AI:", reply(model, t))
