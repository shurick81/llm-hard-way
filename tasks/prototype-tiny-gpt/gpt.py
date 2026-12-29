import json, re
import numpy as np

# ---- the model, written plainly ----

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def layer_norm(x, scale, shift):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * scale + shift

def split_heads(x, heads):                       # (T, D) -> (heads, T, D / heads)
    return x.reshape(len(x), heads, -1).transpose(1, 0, 2)

def attention(x, W, b, heads):
    T, D = x.shape
    q, k, v = np.split(x @ W[b + "qkv.weight"].T + W[b + "qkv.bias"], 3, axis=1)
    q, k, v = split_heads(q, heads), split_heads(k, heads), split_heads(v, heads)
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(np.float32(D // heads))
    future = np.triu(np.ones((T, T), dtype=bool), 1)
    scores[:, future] = -np.inf                  # a token can't look at later tokens
    mixed = softmax(scores) @ v
    mixed = mixed.transpose(1, 0, 2).reshape(T, D)
    return mixed @ W[b + "out.weight"].T + W[b + "out.bias"]

def feed_forward(x, W, b):
    x = np.maximum(0, x @ W[b + "up.weight"].T + W[b + "up.bias"])
    return x @ W[b + "down.weight"].T + W[b + "down.bias"]

def forward(ids, W, layers, heads):
    """Probabilities of the next token after every position: (T, vocabulary)."""
    x = W["tok.weight"][ids] + W["pos.weight"][:len(ids)]
    for i in range(layers):
        b = f"blocks.{i}."
        x = x + attention(layer_norm(x, W[b + "ln1.weight"], W[b + "ln1.bias"]), W, b, heads)
        x = x + feed_forward(layer_norm(x, W[b + "ln2.weight"], W[b + "ln2.bias"]), W, b)
    x = layer_norm(x, W["ln.weight"], W["ln.bias"])
    return softmax(x @ W["tok.weight"].T)

# ---- measured option: remember keys and values, so only new tokens are computed ----

class Cached:
    """Positions are absolute, so when the context is full the cache restarts from its last half."""
    def __init__(self, W, layers, heads, ctx):
        self.W, self.layers, self.heads, self.ctx = W, layers, heads, ctx
        self.start([])
    def start(self, ids):
        self.ids, self.k, self.v = [], [None] * self.layers, [None] * self.layers
        return self.feed(ids) if ids else None
    def next(self, token):
        if len(self.ids) == self.ctx:
            return self.start(self.ids[-self.ctx // 2:] + [token])
        return self.feed([token])
    def feed(self, new):
        W, h, n0 = self.W, self.heads, len(self.ids)
        self.ids = self.ids + list(new); T = len(self.ids)
        x = W["tok.weight"][new] + W["pos.weight"][n0:T]
        future = np.triu(np.ones((len(new), T), dtype=bool), n0 + 1)
        for i in range(self.layers):
            b = f"blocks.{i}."
            y = layer_norm(x, W[b + "ln1.weight"], W[b + "ln1.bias"])
            q, k, v = np.split(y @ W[b + "qkv.weight"].T + W[b + "qkv.bias"], 3, axis=1)
            q, k, v = split_heads(q, h), split_heads(k, h), split_heads(v, h)
            if n0:
                k, v = np.concatenate([self.k[i], k], 1), np.concatenate([self.v[i], v], 1)
            self.k[i], self.v[i] = k, v
            s = q @ k.transpose(0, 2, 1) / np.sqrt(np.float32(k.shape[-1]))
            s[:, future] = -np.inf
            y = (softmax(s) @ v).transpose(1, 0, 2).reshape(len(new), -1)
            x = x + y @ W[b + "out.weight"].T + W[b + "out.bias"]
            x = x + feed_forward(layer_norm(x, W[b + "ln2.weight"], W[b + "ln2.bias"]), W, b)
        x = layer_norm(x[-1:], W["ln.weight"], W["ln.bias"])
        return softmax(x @ W["tok.weight"].T)[0]

# ---- tokens and weights ----

class Tokens:
    def __init__(self, t):
        self.chunk = t["chunk"]
        self.vocab = list(t["chars"]) + [a + b for a, b in t["merges"]]
        self.id = {s: i for i, s in enumerate(self.vocab)}
        self.rank = {tuple(m): i for i, m in enumerate(t["merges"])}
    def encode(self, text):
        text = "".join(c for c in text if c in self.id)
        if not self.chunk: return [self.id[c] for c in text]
        out = []
        for piece in re.findall(self.chunk, text):
            t = list(piece)
            while len(t) > 1:
                pairs = list(zip(t, t[1:]))
                best = min(pairs, key=lambda p: self.rank.get(p, 1e9))
                if best not in self.rank: break
                i = pairs.index(best)
                t[i:i + 2] = [best[0] + best[1]]
            out += [self.id[s] for s in t]
        return out
    def decode(self, ids): return "".join(self.vocab[i] for i in ids)

def load(manifest, raw, dtype):
    flat = np.frombuffer(raw, dtype="<f4" if dtype == "f32" else "<f2").astype(np.float32)
    W, at = {}, 0
    for name, shape in manifest["tensors"]:
        n = int(np.prod(shape))
        W[name] = flat[at:at + n].reshape(shape); at += n
    assert at == len(flat)
    return W

def check(m, W, tk, raw, c):
    """Compare with the probabilities and the greedy text PyTorch gave."""
    want, at, worst = np.frombuffer(raw, "<f4"), 0, 0.0
    for ids in c["inputs"]:
        p = forward(ids, W, m["layers"], m["heads"])
        worst = max(worst, float(np.abs(p - want[at:at + p.size].reshape(p.shape)).max())); at += p.size
    assert at == want.size
    ids = tk.encode("Joey:")
    for _ in range(100):
        ids.append(int(forward(ids[-m["ctx"]:], W, m["layers"], m["heads"])[-1].argmax()))
    same = 0
    while same < 100 and ids[-100 + same] == c["greedy"][-100 + same]: same += 1
    return {"max_diff": worst, "greedy_same": same, "encode_ok": all(tk.encode(s) == e for s, e in c["encode"])}
