"""Loads an MLX model from disk and exposes what happens inside it.

The forward pass is written out here, using the model's own weights, so that every
intermediate value can be read, changed, or differentiated. On load it is compared
with the mlx-lm implementation; a model whose results do not match is refused.

Vocabulary
  residual  the running vector at one token; layer L's row is its value AFTER layer L
  neuron    one MLP hidden unit: act(gate_proj x) * up_proj x, the input to down_proj
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

GEMMA = {"gemma3_text", "gemma3"}
PLAIN = {"qwen3", "llama"}
sg = mx.stop_gradient


def find_models(roots):
    """MLX model folders (config + safetensors) with a supported architecture."""
    out, seen = [], set()
    for root in roots:
        root = Path(root).expanduser()
        if not root.exists():
            continue
        for depth in ("*", "*/*", "*/snapshots/*"):
            for d in root.glob(depth):
                cfg = d / "config.json"
                if not cfg.is_file() or not any(d.glob("*.safetensors")):
                    continue
                real = d.resolve()
                if real in seen:
                    continue
                seen.add(real)
                try:
                    c = json.loads(cfg.read_text())
                except ValueError:
                    continue
                name = d.name
                if d.parent.name == "snapshots":
                    name = d.parent.parent.name.replace("models--", "").replace("--", "/")
                size = sum(f.stat().st_size for f in d.glob("*.safetensors"))
                out.append({"name": name, "path": str(real), "type": c.get("model_type"),
                            "gb": round(size / 1e9, 1),
                            "supported": c.get("model_type") in GEMMA | PLAIN})
    return sorted(out, key=lambda m: (not m["supported"], m["gb"]))


class Explorer:
    def __init__(self, path, name=None):
        self.path = str(path)
        self.name = (name or Path(path).name).replace("/", "--")
        self.model, self.tok = load(self.path)
        lm = getattr(self.model, "language_model", self.model)
        self.lm, self.core = lm, lm.model
        self.type = lm.args.model_type
        if self.type not in GEMMA | PLAIN:
            raise ValueError(f"Architecture {self.type} is not supported yet")
        self.gemma = self.type in GEMMA
        self.layers = self.core.layers
        self.L = len(self.layers)
        self.D = self.core.embed_tokens(mx.array([[0]])).shape[-1]
        self.act = nn.gelu_approx if self.gemma else nn.silu
        self.parity = self._check_parity()
        self.mean_norm = None

    # ---- text -------------------------------------------------------------
    def encode(self, text, chat):
        if chat:
            ids = self.tok.apply_chat_template([{"role": "user", "content": text}],
                                               add_generation_prompt=True, tokenize=True)
            return list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        return list(self.tok.encode(text))

    def piece(self, i):
        return self.tok.decode([int(i)])

    # ---- forward pass -----------------------------------------------------
    def embed(self, ids):
        h = self.core.embed_tokens(mx.array([ids]))
        if self.gemma:
            h = h * mx.array(self.lm.args.hidden_size ** 0.5, mx.bfloat16).astype(h.dtype)
        return h.astype(mx.float32)

    def _norm(self, m, x, frozen):
        if not frozen:
            return m(x)
        # A frozen norm keeps the scale it had and becomes a linear map.
        w = (1.0 + m.weight) if self.gemma else m.weight
        rms = mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + m.eps)
        return x * w.astype(mx.float32) / sg(rms)

    def _attn(self, a, x, mask, frozen, want):
        B, T, _ = x.shape
        nh = a.n_heads
        nkv = a.n_kv_heads
        q = a.q_proj(x).reshape(B, T, nh, -1)
        k = a.k_proj(x).reshape(B, T, nkv, -1)
        v = a.v_proj(x).reshape(B, T, nkv, -1).transpose(0, 2, 1, 3)
        if hasattr(a, "q_norm"):
            q, k = a.q_norm(q), a.k_norm(k)
        q, k = a.rope(q.transpose(0, 2, 1, 3)), a.rope(k.transpose(0, 2, 1, 3))
        k, v = mx.repeat(k, nh // nkv, 1), mx.repeat(v, nh // nkv, 1)
        s = (q @ k.transpose(0, 1, 3, 2)).astype(mx.float32) * a.scale + mask
        p = mx.softmax(s, axis=-1)
        if frozen:
            p = sg(p)  # where each head looks is taken as given
        o = (p.astype(v.dtype) @ v).transpose(0, 2, 1, 3).reshape(B, T, -1)
        return a.o_proj(o), (p if want else None)

    def _masks(self, T):
        i = mx.arange(T)
        full = mx.where(i[:, None] < i[None], -1e9, 0.0)
        if not self.gemma:
            return [full] * self.L
        w, pat = self.core.window_size, self.core.sliding_window_pattern
        slide = mx.where((i[:, None] - i[None]) >= w, -1e9, full)
        return [full if n % pat == pat - 1 else slide for n in range(self.L)]

    def forward(self, ids, frozen=False, want=(), mlp_bias=None, nudge=None, steer=None):
        """Returns (logits, captured).

        frozen    attention patterns, norm scales and MLP outputs are held fixed, so the
                  output is a linear function of what each neuron and embedding wrote
        mlp_bias  {layer: array added to the neurons} for differentiating
        nudge     array added to the embeddings, for differentiating
        steer     (vectors [L, D] at full strength, layers, multiplier, optional token mask [T])
        """
        h = self.embed(ids)
        if nudge is not None:
            h = h + nudge
        masks = self._masks(h.shape[1])
        cap = {k: [] for k in want}
        for n, lay in enumerate(self.layers):
            r, p = self._attn(lay.self_attn, self._norm(lay.input_layernorm, h, frozen),
                              masks[n], frozen, "attn" in want)
            if self.gemma:
                r = self._norm(lay.post_attention_layernorm, r, frozen)
            mid = h + r
            pre = lay.pre_feedforward_layernorm if self.gemma else lay.post_attention_layernorm
            x = self._norm(pre, mid, frozen)
            if "mlp_in" in want:
                cap["mlp_in"].append(x)
            z = self.act(lay.mlp.gate_proj(x)) * lay.mlp.up_proj(x)
            if frozen:
                z = sg(z)
            if mlp_bias is not None and n in mlp_bias:
                z = z + mlp_bias[n]
            r = lay.mlp.down_proj(z)
            if self.gemma:
                r = self._norm(lay.post_feedforward_layernorm, r, frozen)
            h = mid + r
            if steer is not None and n in steer[1]:
                add = steer[0][n] * steer[2]
                h = h + (add if len(steer) < 4 else steer[3][:, None] * add)
            for key, val in (("resid", h), ("neurons", z), ("attn", p)):
                if key in want:
                    cap[key].append(val)
        return self.unembed(self._norm(self.core.norm, h, frozen)), cap

    def unembed(self, h):
        if hasattr(self.lm, "lm_head"):
            return self.lm.lm_head(h)
        return self.core.embed_tokens.as_linear(h)

    def _check_parity(self):
        ids = self.encode("The quick brown fox jumps over the lazy dog because", False)
        ref = self.lm(mx.array([ids])).astype(mx.float32)[0]
        got = self.forward(ids)[0].astype(mx.float32)[0]
        cos = mx.sum(ref * got, -1) / (mx.linalg.norm(ref, axis=-1) * mx.linalg.norm(got, axis=-1))
        same = mx.mean((mx.argmax(ref, -1) == mx.argmax(got, -1)).astype(mx.float32))
        res = {"min_cosine": round(float(cos.min()), 5), "same_top_token": round(float(same), 3)}
        if res["min_cosine"] < 0.99:
            raise ValueError(f"This model's internals do not match mlx-lm ({res}), refusing to use it")
        return res

    # ---- reading a prompt -------------------------------------------------
    def read(self, text, chat=True, top=12):
        ids = self.encode(text, chat)
        logits, cap = self.forward(ids, want=("resid", "neurons"))
        resid = mx.stack([self.embed(ids)[0]] + [r[0] for r in cap["resid"]])  # L+1,T,D
        write = mx.linalg.norm(resid[1:] - resid[:-1], axis=-1) / mx.linalg.norm(resid[:-1], axis=-1)
        neurons = mx.stack([z[0] for z in cap["neurons"]]).astype(mx.float32)
        mx.eval(logits, resid, write, neurons)
        lens, ltop = [], []
        for n in range(self.L):
            p = mx.softmax(self.unembed(self.core.norm(resid[n + 1][None]))[0].astype(mx.float32), -1)
            best = mx.argsort(-p, -1)[:, :5]
            pr = mx.take_along_axis(p, best, -1)
            mx.eval(best, pr)
            lens.append(np.array(best))
            ltop.append(np.array(pr))
        # Rank neurons by the size of what they write, not by raw activation.
        w = self.write_norms()
        score = mx.abs(neurons) * w[:, None]
        idx = mx.argsort(-score, -1)[..., :top]
        val = mx.take_along_axis(neurons, idx, -1)
        p = mx.softmax(logits[0, -1].astype(mx.float32))
        out = mx.argsort(-p)[:10]
        mx.eval(idx, val, out, p)
        idx, val = np.array(idx), np.array(val)
        return {
            "ids": ids, "tokens": [self.piece(i) for i in ids],
            "write": np.array(write).round(4).tolist(),
            "lens": [[[[self.piece(t), round(float(q), 4)] for t, q in zip(a, b)]
                      for a, b in zip(la, lb)] for la, lb in zip(lens, ltop)],
            "neurons": [[[[int(i), round(float(v), 3)] for i, v in zip(a, b)]
                         for a, b in zip(la, lb)] for la, lb in zip(idx, val)],
            "next": [[self.piece(i), round(float(p[i]), 4), int(i)] for i in out.tolist()],
        }, {"resid": np.array(resid[1:]), "neurons": np.array(neurons)}

    def write_norms(self):
        if not hasattr(self, "_wn"):
            rows = []
            for lay in self.layers:
                d = lay.mlp.down_proj
                w = d.weight
                if hasattr(d, "scales"):
                    w = mx.dequantize(w, d.scales, getattr(d, "biases", None), d.group_size, d.bits)
                rows.append(mx.linalg.norm(w.astype(mx.float32), axis=0))
                mx.eval(rows[-1])
            self._wn = mx.stack(rows)
        return self._wn

    def neuron_words(self, layer, i, k=8):
        """Tokens whose score this neuron raises and lowers when its value is positive."""
        lay = self.layers[layer]
        one = mx.zeros((1, 1, lay.mlp.gate_proj(mx.zeros((1, 1, self.D))).shape[-1]))
        one[0, 0, i] = 1.0
        v = lay.mlp.down_proj(one)
        if self.gemma:
            v = v * (1.0 + lay.post_feedforward_layernorm.weight)
        return self.vector_words(v[0, 0], k)

    def vector_words(self, v, k=8):
        """Tokens a residual-stream direction pushes up and down, read straight off."""
        w = (1.0 + self.core.norm.weight) if self.gemma else self.core.norm.weight
        s = self.unembed((mx.array(v) * w)[None, None].astype(mx.float32))[0, 0]
        s = s.astype(mx.float32) - mx.mean(s.astype(mx.float32))
        o = np.array(mx.argsort(-s))
        return {"up": [self.piece(t) for t in o[:k]], "down": [self.piece(t) for t in o[-k:][::-1]]}

    # ---- paths ------------------------------------------------------------
    def paths(self, ids, target=None, versus=None, top=36):
        """Which neurons and words push the next-token score, and which feed which.

        With attention patterns and norm scales frozen, the score is exactly the sum of
        what each neuron (value * gradient) and each embedding sent to it directly.
        `coverage` reports how well that sum matches, and is a check on the method.
        """
        T = len(ids)
        logits, cap = self.forward(ids, want=("neurons",))
        z = [a[0].astype(mx.float32) for a in cap["neurons"]]
        if target is None:
            target = int(mx.argmax(logits[0, -1]))
        width = z[0].shape[-1]
        zero = {n: mx.zeros((1, T, width)) for n in range(self.L)}
        flat = mx.zeros((1, T, self.D))
        emb = self.embed(ids)[0]

        def score(bias, nudge):
            lg = self.forward(ids, True, mlp_bias=bias, nudge=nudge)[0][0, -1].astype(mx.float32)
            return lg[target] - (lg[versus] if versus is not None else 0.0)

        val, (gb, ge) = mx.value_and_grad(score, argnums=(0, 1))(zero, flat)
        contrib = mx.stack([gb[n][0] * z[n] for n in range(self.L)])
        econ = mx.sum(ge[0] * emb, -1)
        mx.eval(val, contrib, econ)
        c = np.array(contrib)
        order = np.argsort(-np.abs(c).ravel())[:top]
        nodes = []
        for f in order:
            n, t, i = np.unravel_index(f, c.shape)
            nodes.append({"layer": int(n), "pos": int(t), "neuron": int(i),
                          "act": round(float(z[n][int(t), int(i)]), 3), "to_out": float(c[n, t, i])})
        nodes.sort(key=lambda d: (d["layer"], d["pos"]))
        edges = []
        # One backward pass per kept neuron: what its input received directly from earlier ones.
        for j, d in enumerate(nodes):
            n, t, i = d["layer"], d["pos"], d["neuron"]
            mlp = self.layers[n].mlp

            def drive(bias, nudge):
                _, cc = self.forward(ids, True, mlp_bias=bias, nudge=nudge, want=("mlp_in",))
                x = cc["mlp_in"][n][0, t]
                g, u = mlp.gate_proj(x[None])[0, i], mlp.up_proj(x[None])[0, i]
                return self.act(g) * u

            sub = {m: zero[m] for m in range(n)}
            if sub:
                gb, ge = mx.grad(drive, argnums=(0, 1))(sub, flat)
            else:
                gb, ge = {}, mx.grad(lambda e: drive(None, e))(flat)
            e_in = mx.sum(ge[0] * emb, -1)
            mx.eval(e_in, *gb.values())
            for k, s in enumerate(nodes):
                if s["layer"] < n and s["pos"] <= t:
                    w = float(gb[s["layer"]][0, s["pos"], s["neuron"]]) * s["act"]
                    edges.append([f"n{k}", f"n{j}", w])
            edges += [[f"e{p}", f"n{j}", float(e_in[p])] for p in range(t + 1)]
        for k, d in enumerate(nodes):
            edges.append([f"n{k}", "out", d["to_out"]])
        edges += [[f"e{p}", "out", float(econ[p])] for p in range(T)]
        total = float(contrib.sum() + econ.sum())
        kept = float(sum(d["to_out"] for d in nodes))
        return {"target": [target, self.piece(target)],
                "versus": [versus, self.piece(versus)] if versus is not None else None,
                "nodes": nodes, "edges": edges, "score": float(val), "sum": total,
                "coverage": total / float(val) if float(val) else None,
                "kept": kept, "neurons_total": float(contrib.sum()),
                "abs_share": float(np.abs(c).ravel()[order].sum() / np.abs(c).sum())}

    # ---- pooled activations and generation ----------------------------------
    def pooled(self, ids, start):
        """Mean residual at every layer over tokens from `start` on, and mean norms."""
        _, cap = self.forward(ids, want=("resid",))
        r = mx.stack([a[0] for a in cap["resid"]])[:, start:]
        m, nrm = r.mean(1), mx.linalg.norm(r, axis=-1).mean(1)
        mx.eval(m, nrm)
        return np.array(m), np.array(nrm)

    def generate(self, ids, n=80, steer=None, temp=0.0, seed=0):
        """Plain generation; with `steer`, the vector is added through layer wrappers."""
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seed)
        old = list(self.core.layers)
        if steer is not None:
            vec, lays, k = steer
            for n_ in lays:
                self.core.layers[n_] = _Steered(old[n_], vec[n_] * k)
        try:
            return generate(self.lm if self.lm is not self.model else self.model, self.tok, ids,
                            max_tokens=n, sampler=make_sampler(temp))
        finally:
            for n_, lay in enumerate(old):
                self.core.layers[n_] = lay


class _Steered(nn.Module):
    def __init__(self, inner, vec):
        super().__init__()
        self.inner, self.vec = inner, vec

    def __call__(self, x, *a, **k):
        h = self.inner(x, *a, **k)
        return h + self.vec.astype(h.dtype)
