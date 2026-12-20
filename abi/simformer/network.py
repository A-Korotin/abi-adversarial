"""Компактная реализация Simformer (Gloeckler et al., ICML 2024) на JAX/Flax.

Каждая скалярная переменная (φ, θ, x) — отдельный токен. Трансформер учит
score совместного распределения в VE-SDE диффузии. Маска условия
(какие токены даны, какие сэмплируются) случайно меняется при обучении,
поэтому одна сеть умеет: p(φ|θ,x), p(x|φ,θ), p(θ,x|φ), p(θ|φ,x) и т.д.
Интервальные условия (например sold_share ≥ 0.8) — через guidance.
"""
import math

import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
import optax

SIG_MIN, SIG_MAX = 1e-2, 10.0


def sigma(t):
    return SIG_MIN * (SIG_MAX / SIG_MIN) ** t


class Block(nn.Module):
    d: int
    heads: int

    @nn.compact
    def __call__(self, h):
        y = nn.LayerNorm()(h)
        y = nn.MultiHeadDotProductAttention(num_heads=self.heads, qkv_features=self.d)(y, y)
        h = h + y
        y = nn.LayerNorm()(h)
        y = nn.Dense(2 * self.d)(y)
        y = nn.gelu(y)
        return h + nn.Dense(self.d)(y)


class Simformer(nn.Module):
    n_vars: int
    d: int = 96
    depth: int = 4
    heads: int = 4

    @nn.compact
    def __call__(self, x_t, cond, t):
        # x_t: (B,D) cond: (B,D) {0,1}, t: (B,)
        s = sigma(t)[:, None]
        c_in = jnp.where(cond > 0, 1.0, 1.0 / jnp.sqrt(1.0 + s ** 2))
        v = (x_t * c_in)[..., None]
        ids = self.param("var_emb", nn.initializers.normal(0.5), (self.n_vars, self.d))
        cemb = self.param("cond_emb", nn.initializers.normal(0.5), (2, self.d))
        freqs = jnp.exp(jnp.linspace(0, math.log(100.0), self.d // 2))
        lt = jnp.log(s) / 4.0
        temb = jnp.concatenate([jnp.sin(lt * freqs), jnp.cos(lt * freqs)], -1)
        temb = nn.Dense(self.d)(nn.gelu(nn.Dense(self.d)(temb)))
        h = nn.Dense(self.d)(v) + ids[None] + cemb[cond.astype(jnp.int32)] + temb[:, None, :]
        for _ in range(self.depth):
            h = Block(self.d, self.heads)(h)
        h = nn.LayerNorm()(h)
        # Exact conditional mean of noise for independent standard normal tokens.
        # Learn only the correction for dependencies and non-Gaussian marginals.
        residual = nn.Dense(1, kernel_init=nn.initializers.zeros)(h)[..., 0]
        return (s * x_t / (1 + s**2)) + residual / jnp.sqrt(1 + s**2)


# ---------------------------------------------------------------- маски условий
class MaskSampler:
    """Режимы маски: joint, posterior, likelihood, inverse, random."""

    def __init__(self, groups, probs=(0.05, 0.55, 0.2, 0.1, 0.1)):
        self.g = groups  # dict name -> np.array индексов
        self.D = sum(len(v) for v in groups.values())
        self.p = np.array(probs) / sum(probs)

    def __call__(self, rng, B):
        m = np.zeros((B, self.D), np.float32)
        mode = rng.choice(5, B, p=self.p)
        phi, th, x = self.g["phi"], self.g["theta"], self.g["x"]
        for b in range(B):
            if mode[b] == 1:
                m[b, th] = 1
                m[b, x] = 1
            elif mode[b] == 2:
                m[b, phi] = 1
                m[b, th] = 1
            elif mode[b] == 3:
                m[b, phi] = 1
                m[b, x] = rng.random(len(x)) < rng.random()
            elif mode[b] == 4:
                m[b] = rng.random(self.D) < rng.uniform(0.1, 0.9)
        return m


# ---------------------------------------------------------------- обучение
def make_train(model, tx):
    def loss_fn(params, x0, cond, key):
        k1, k2 = jax.random.split(key)
        B = x0.shape[0]
        t = jax.random.uniform(k1, (B,), minval=1e-3, maxval=1.0)
        eps = jax.random.normal(k2, x0.shape)
        s = sigma(t)[:, None]
        x_t = jnp.where(cond > 0, x0, x0 + s * eps)
        pred = model.apply(params, x_t, cond, t)
        w = 1.0 - cond
        return jnp.sum(w * (pred - eps) ** 2) / jnp.maximum(w.sum(), 1.0)

    @jax.jit
    def step(params, opt, x0, cond, key):
        loss, g = jax.value_and_grad(loss_fn)(params, x0, cond, key)
        upd, opt = tx.update(g, opt, params)
        return optax.apply_updates(params, upd), opt, loss

    return step


# ---------------------------------------------------------------- сэмплирование
def make_sampler(model, D):
    """Возвращает jit-функцию sample(params, key, cond_vals, cond_mask, n, steps, guide).

    guide: (idx, lo, hi, k) — массивы ограничений lo <= x[idx] <= hi в
    нормированных единицах; k — сила guidance (0 = выключено).
    Реализация guidance: ∇_{x_t} log σ(-k·c(x̂0)), x̂0 — оценка Твиди (как в статье).
    """

    def eps_fn(params, x, cond, t):
        return model.apply(params, x, cond, jnp.full((x.shape[0],), t))

    def guide_logp(params, x, cond, t, gidx, glo, ghi, gk):
        e = eps_fn(params, x, cond, t)
        x0 = x - sigma(t) * e
        v = x0[:, gidx]
        lp = jax.nn.log_sigmoid(gk * (v - glo)) + jax.nn.log_sigmoid(gk * (ghi - v))
        return lp.sum(), e

    def sample(params, key, cvals, cmask, n, steps, gidx, glo, ghi, gk, ode=False):
        ts = jnp.linspace(1.0, 1e-3, steps + 1)
        key, k0 = jax.random.split(key)
        x = jax.random.normal(k0, (n, D)) * SIG_MAX
        cm = jnp.broadcast_to(cmask, (n, D))
        cv = jnp.broadcast_to(cvals, (n, D))
        x = jnp.where(cm > 0, cv, x)

        def body(carry, i):
            x, key = carry
            t, tn = ts[i], ts[i + 1]
            s = sigma(t)
            if gidx.size:
                ggrad, e = jax.grad(guide_logp, argnums=1, has_aux=True)(
                    params, x, cm, t, gidx, glo, ghi, gk
                )
                score = -e / s + ggrad
            else:
                score = -eps_fn(params, x, cm, t) / s
            g2 = sigma(t) ** 2 - sigma(tn) ** 2  # дискретный аналог ∫g²dt
            key, k = jax.random.split(key)
            if ode:
                x_new = x + 0.5 * g2 * score
            else:
                x_new = x + g2 * score + jnp.sqrt(g2) * jax.random.normal(k, x.shape)
            x_new = jnp.where(cm > 0, cv, x_new)
            return (x_new, key), None

        (x, _), _ = jax.lax.scan(body, (x, key), jnp.arange(steps))
        # финальный шаг денойзинга (Твиди)
        e = eps_fn(params, x, cm, ts[-1])
        x = jnp.where(cm > 0, cv, x - sigma(ts[-1]) * e)
        return x

    return jax.jit(sample, static_argnums=(4, 5, 10))
