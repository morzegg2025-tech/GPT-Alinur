"""
Мини-GPT на чистом numpy: символьная языковая модель-трансформер.
Всё написано с нуля, включая обратное распространение ошибки и оптимизатор Adam.

Запуск:
  python mini_gpt.py train                 # обучение на data/input.txt
  python mini_gpt.py generate "Привет"     # генерация текста
  python mini_gpt.py gradcheck             # проверка правильности градиентов
"""
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "input.txt")
CKPT = os.path.join(HERE, "model.npz")

CFG = dict(block=64, d=64, heads=4, layers=2, batch=16,
           steps=2000, lr=3e-3, seed=1)


# ---------------------------------------------------------------- слои
def gelu(u):
    c = np.sqrt(2 / np.pi)
    t = np.tanh(c * (u + 0.044715 * u ** 3))
    return 0.5 * u * (1 + t), t

def gelu_back(du_out, u, t):
    c = np.sqrt(2 / np.pi)
    dt = (1 - t ** 2) * c * (1 + 3 * 0.044715 * u ** 2)
    return du_out * (0.5 * (1 + t) + 0.5 * u * dt)

def ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = (x - mu) * inv
    return xh * g + b, (xh, inv)

def ln_bwd(dy, cache, g):
    xh, inv = cache
    dg = (dy * xh).reshape(-1, xh.shape[-1]).sum(0)
    db = dy.reshape(-1, xh.shape[-1]).sum(0)
    dxh = dy * g
    dx = inv * (dxh - dxh.mean(-1, keepdims=True)
                - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, dg, db


# ---------------------------------------------------------------- модель
def init_params(V, cfg, dtype=np.float32):
    rng = np.random.default_rng(cfg["seed"])
    d, L, T = cfg["d"], cfg["layers"], cfg["block"]
    n = lambda *s, sc=0.02: (rng.standard_normal(s) * sc).astype(dtype)
    p = {"tok": n(V, d), "pos": n(T, d),
         "lnf_g": np.ones(d, dtype), "lnf_b": np.zeros(d, dtype)}
    for i in range(L):
        s = 0.02 / np.sqrt(2 * L)
        p.update({
            f"l{i}_ln1_g": np.ones(d, dtype), f"l{i}_ln1_b": np.zeros(d, dtype),
            f"l{i}_qkv_w": n(d, 3 * d), f"l{i}_qkv_b": np.zeros(3 * d, dtype),
            f"l{i}_o_w": n(d, d, sc=s), f"l{i}_o_b": np.zeros(d, dtype),
            f"l{i}_ln2_g": np.ones(d, dtype), f"l{i}_ln2_b": np.zeros(d, dtype),
            f"l{i}_f1_w": n(d, 4 * d), f"l{i}_f1_b": np.zeros(4 * d, dtype),
            f"l{i}_f2_w": n(4 * d, d, sc=s), f"l{i}_f2_b": np.zeros(d, dtype),
        })
    return p

def forward(p, idx, cfg, targets=None):
    B, T = idx.shape
    d, H, L = cfg["d"], cfg["heads"], cfg["layers"]
    hd = d // H
    x = p["tok"][idx] + p["pos"][:T]
    mask = np.triu(np.ones((T, T), bool), 1)
    caches = []
    for i in range(L):
        c = {}
        h, c["ln1"] = ln_fwd(x, p[f"l{i}_ln1_g"], p[f"l{i}_ln1_b"]); c["h"] = h
        qkv = h @ p[f"l{i}_qkv_w"] + p[f"l{i}_qkv_b"]
        q, k, v = np.split(qkv, 3, -1)
        sh = lambda a: a.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        q, k, v = sh(q), sh(k), sh(v)
        s = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)
        s = np.where(mask, -1e9, s)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        pr = e / e.sum(-1, keepdims=True)
        o = (pr @ v).transpose(0, 2, 1, 3).reshape(B, T, d)
        c.update(q=q, k=k, v=v, pr=pr, o=o)
        x = x + o @ p[f"l{i}_o_w"] + p[f"l{i}_o_b"]
        h2, c["ln2"] = ln_fwd(x, p[f"l{i}_ln2_g"], p[f"l{i}_ln2_b"]); c["h2"] = h2
        u = h2 @ p[f"l{i}_f1_w"] + p[f"l{i}_f1_b"]
        g, t = gelu(u)
        c.update(u=u, g=g, t=t)
        x = x + g @ p[f"l{i}_f2_w"] + p[f"l{i}_f2_b"]
        caches.append(c)
    xf, cf = ln_fwd(x, p["lnf_g"], p["lnf_b"])
    logits = xf @ p["tok"].T  # веса эмбеддингов общие со входом
    if targets is None:
        return logits, None
    z = logits - logits.max(-1, keepdims=True)
    pr = np.exp(z); pr /= pr.sum(-1, keepdims=True)
    loss = -np.log(pr[np.arange(B)[:, None], np.arange(T)[None], targets] + 1e-12).mean()
    return loss, (idx, targets, caches, cf, xf, pr)

def backward(p, cache, cfg):
    idx, targets, caches, cf, xf, pr = cache
    B, T = idx.shape
    d, H, L = cfg["d"], cfg["heads"], cfg["layers"]
    hd = d // H
    V = p["tok"].shape[0]
    G = {k: np.zeros_like(v) for k, v in p.items()}
    dl = pr.copy()
    dl[np.arange(B)[:, None], np.arange(T)[None], targets] -= 1
    dl /= B * T
    G["tok"] += dl.reshape(-1, V).T @ xf.reshape(-1, d)
    dxf = dl @ p["tok"]
    dx, G["lnf_g"], G["lnf_b"] = ln_bwd(dxf, cf, p["lnf_g"])
    for i in reversed(range(L)):
        c = caches[i]
        # MLP
        dm = dx
        G[f"l{i}_f2_w"] = c["g"].reshape(-1, 4 * d).T @ dm.reshape(-1, d)
        G[f"l{i}_f2_b"] = dm.reshape(-1, d).sum(0)
        du = gelu_back(dm @ p[f"l{i}_f2_w"].T, c["u"], c["t"])
        G[f"l{i}_f1_w"] = c["h2"].reshape(-1, d).T @ du.reshape(-1, 4 * d)
        G[f"l{i}_f1_b"] = du.reshape(-1, 4 * d).sum(0)
        dh2 = du @ p[f"l{i}_f1_w"].T
        dxx, G[f"l{i}_ln2_g"], G[f"l{i}_ln2_b"] = ln_bwd(dh2, c["ln2"], p[f"l{i}_ln2_g"])
        dx = dx + dxx
        # внимание
        G[f"l{i}_o_w"] = c["o"].reshape(-1, d).T @ dx.reshape(-1, d)
        G[f"l{i}_o_b"] = dx.reshape(-1, d).sum(0)
        do = (dx @ p[f"l{i}_o_w"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        dpr = do @ c["v"].transpose(0, 1, 3, 2)
        dv = c["pr"].transpose(0, 1, 3, 2) @ do
        ds = c["pr"] * (dpr - (dpr * c["pr"]).sum(-1, keepdims=True)) / np.sqrt(hd)
        dq = ds @ c["k"]
        dk = ds.transpose(0, 1, 3, 2) @ c["q"]
        un = lambda a: a.transpose(0, 2, 1, 3).reshape(B, T, d)
        dqkv = np.concatenate([un(dq), un(dk), un(dv)], -1)
        G[f"l{i}_qkv_w"] = c["h"].reshape(-1, d).T @ dqkv.reshape(-1, 3 * d)
        G[f"l{i}_qkv_b"] = dqkv.reshape(-1, 3 * d).sum(0)
        dh = dqkv @ p[f"l{i}_qkv_w"].T
        dxx, G[f"l{i}_ln1_g"], G[f"l{i}_ln1_b"] = ln_bwd(dh, c["ln1"], p[f"l{i}_ln1_g"])
        dx = dx + dxx
    np.add.at(G["tok"], idx, dx)
    G["pos"][:T] += dx.sum(0)
    return G


# ---------------------------------------------------------------- данные и обучение
def load_text():
    with open(DATA, encoding="utf-8") as f:
        return f.read()

def adam_step(p, G, m, v, t, lr, clip=1.0, b1=0.9, b2=0.99, wd=0.01):
    gn = np.sqrt(sum((g.astype(np.float64) ** 2).sum() for g in G.values()))
    sc = min(1.0, clip / (gn + 1e-6))
    for k in p:
        g = G[k] * sc
        m[k] = b1 * m[k] + (1 - b1) * g
        v[k] = b2 * v[k] + (1 - b2) * g * g
        mh = m[k] / (1 - b1 ** t); vh = v[k] / (1 - b2 ** t)
        if p[k].ndim > 1:
            p[k] -= lr * wd * p[k]
        p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)
    return gn

def save(p, chars, cfg):
    np.savez(CKPT, chars=np.array(list(chars)), cfg=json.dumps(cfg), **p)

def load():
    z = np.load(CKPT, allow_pickle=False)
    cfg = json.loads(str(z["cfg"]))
    chars = "".join(z["chars"].tolist())
    p = {k: z[k] for k in z.files if k not in ("chars", "cfg")}
    return p, chars, cfg

def train():
    cfg = dict(CFG)
    for a in sys.argv[2:]:               # например: steps=3000 d=96
        k, val = a.split("=")
        cfg[k] = type(CFG[k])(val)
    text = load_text()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    data = np.array([stoi[c] for c in text], dtype=np.int64)
    n_val = max(cfg["block"] + 2, len(data) // 10)
    tr, va = data[:-n_val], data[-n_val:]
    print(f"символов: {len(data)}, словарь: {len(chars)}, "
          f"параметров: ", end="")
    p = init_params(len(chars), cfg)
    print(sum(v.size for v in p.values()))
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v_ = {k: np.zeros_like(v) for k, v in p.items()}
    rng = np.random.default_rng(cfg["seed"])
    T, B = cfg["block"], cfg["batch"]

    def batch(src):
        ix = rng.integers(0, len(src) - T - 1, B)
        x = np.stack([src[i:i + T] for i in ix])
        y = np.stack([src[i + 1:i + T + 1] for i in ix])
        return x, y

    t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        warm = min(1.0, step / 50)
        lr = cfg["lr"] * warm * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * step / cfg["steps"])))
        x, y = batch(tr)
        loss, cache = forward(p, x, cfg, y)
        G = backward(p, cache, cfg)
        adam_step(p, G, m, v_, step, lr)
        if step % 100 == 0 or step == 1:
            xv, yv = batch(va)
            vl, _ = forward(p, xv, cfg, yv)
            print(f"шаг {step:5d}  loss {loss:.3f}  val {vl:.3f}  "
                  f"{time.time() - t0:.0f}с", flush=True)
        if step % 500 == 0:
            save(p, chars, cfg)
    save(p, chars, cfg)
    print("сохранено:", CKPT)

def generate(prompt="", n=400, temp=0.8, top_k=20, seed=None):
    p, chars, cfg = load()
    stoi = {c: i for i, c in enumerate(chars)}
    rng = np.random.default_rng(seed)
    ids = [stoi[c] for c in prompt if c in stoi] or [stoi.get("\n", 0)]
    for _ in range(n):
        ctx = np.array([ids[-cfg["block"]:]])
        logits, _ = forward(p, ctx, cfg)
        lg = logits[0, -1].astype(np.float64) / temp
        if top_k:
            lg[lg < np.sort(lg)[-top_k]] = -1e9
        pr = np.exp(lg - lg.max()); pr /= pr.sum()
        ids.append(int(rng.choice(len(pr), p=pr)))
    return "".join(chars[i] for i in ids)

def gradcheck():
    cfg = dict(block=8, d=16, heads=2, layers=2, seed=0)
    V = 11
    p = init_params(V, cfg, np.float64)
    rng = np.random.default_rng(0)
    for k in p:                           # крупнее значения, чтобы проверка была строгой
        p[k] = p[k] + rng.standard_normal(p[k].shape) * 0.1
    x = rng.integers(0, V, (3, 8)); y = rng.integers(0, V, (3, 8))
    loss, cache = forward(p, x, cfg, y)
    G = backward(p, cache, cfg)
    worst = 0
    for k in p:
        for _ in range(4):
            ix = tuple(rng.integers(0, s) for s in p[k].shape)
            old = p[k][ix]; e = 1e-6
            p[k][ix] = old + e; lp, _ = forward(p, x, cfg, y)
            p[k][ix] = old - e; lm, _ = forward(p, x, cfg, y)
            p[k][ix] = old
            num = (lp - lm) / (2 * e)
            rel = abs(num - G[k][ix]) / (abs(num) + abs(G[k][ix]) + 1e-4)
            worst = max(worst, rel)
    print(f"макс. относительная ошибка градиента: {worst:.2e}",
          "OK" if worst < 1e-5 else "ОШИБКА")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "train"
    if cmd == "train": train()
    elif cmd == "generate":
        print(generate(sys.argv[2] if len(sys.argv) > 2 else ""))
    elif cmd == "gradcheck": gradcheck()
    else: print(__doc__)
