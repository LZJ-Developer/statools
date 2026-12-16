"""`Step`'s construction half: buffers, parameters, graphs and pass helpers."""

from typing import NamedTuple

import numpy as np

from statools.kernels.core import Graph, U, fbits

# Reached through the module, not imported as a bare name: ``tools/
# profile_stamo_step.py`` patches ``_spatial_edges`` to time it, and a bound
# function would bypass the patch.
from statools.kernels.stamo import _graph_host


class _Guidance(NamedTuple):
    """Read-only full graph buffers shared within one Trainer.set_graph."""
    forward: dict
    reverse: dict
    doubled: dict
    attention: np.ndarray
    buffers: dict
    shapes: dict


class _StepBuild:
    """Buffers and parameters: everything a step allocates before it runs."""

    # ---- construction --------------------------------------------------
    def _tensor(self, name, arr, param=False):
        # a resident parameter's buffer already holds the value this step
        # starts from (the previous step's Adam update), and so does its
        # RMSprop moment: `resident` hands those buffers back instead of
        # reading them to the host and uploading them again. ``arr`` is then
        # the parameter's shape, not its values -- nothing is drawn for it.
        buf = self.resident.get(name) if param else None
        if buf is None:
            a = np.ascontiguousarray(arr, np.float32)
            buf = self.dev.up(a)
            shape = a.shape
        else:
            a = None
            # `get` hands back the shape tuple itself for a resident name
            shape = tuple(int(n) for n in arr)
        self.named[name] = buf
        self.shape[name] = shape
        self.bshape[name] = shape
        if param:
            self.p[name] = buf
            self.init[name] = a
            for pre, d in (("g_", self.g), ("sq_", self.sq)):
                b = self.resident.get(pre + name) if pre == "sq_" else None
                if b is None:
                    b = self.dev.buf(shape)
                d[pre + name] = b
                self.named[pre + name] = b
        return buf

    def _buf(self, name, shape):
        b = self.dev.buf(shape)
        self.named[name] = b
        self.bshape[name] = tuple(int(x) for x in shape)
        return b

    def _up(self, name, arr):
        a = np.ascontiguousarray(arr)
        b = self.dev.up(a)
        self.named[name] = b
        self.bshape[name] = a.shape
        return b

    def _mk_params(self, H, L, hd, init):
        rng = np.random.RandomState(self.seed)
        K, R, F = self.K, self.R, self.F
        d = {} if init is None else dict(init)

        def xav(k, w):
            a = 1.414 * np.sqrt(6.0 / (k + max(w, 1)))
            return ((rng.rand(k, w) if w > 1 else rng.rand(k)) * 2 - 1) * a

        def lin(k, w):
            b = 1.0 / np.sqrt(max(k, 1))
            return (rng.rand(k, w) * 2 - 1) * b, (rng.rand(w) * 2 - 1) * b

        def get(name, make):
            """``d``'s value for ``name``, else the initialiser ``make()``.

            ``make`` is a callable, not a value: a step that is handed every
            parameter by ``init`` (or that finds them resident on the device)
            must not draw the ones it discards -- ``W0`` alone is ``R*H`` =
            4.5M randoms per modality (2026-11-29 profile).
            """
            if name in d:
                return np.asarray(d[name], np.float32)
            if name in self.resident:
                return self.resident_shapes[name]
            return make()

        for k in range(K):
            p = f"k{k}_"
            self._tensor(p + "W0", get(p + "W0", lambda r=R[k]: xav(r, H)), True)
            self._tensor(p + "a10", get(p + "a10", lambda: xav(H, 1)), True)
            self._tensor(p + "a20", get(p + "a20", lambda: xav(H, 1)), True)
            self._tensor(p + "bng", get(p + "bng", lambda: np.ones(H)), True)
            self._tensor(p + "bnb", get(p + "bnb", lambda: np.zeros(H)), True)
            self._tensor(p + "Wl", get(p + "Wl", lambda: xav(H, L)), True)
            self._tensor(p + "a1l", get(p + "a1l", lambda: xav(L, 1)), True)
            self._tensor(p + "a2l", get(p + "a2l", lambda: xav(L, 1)), True)
            self._tensor(p + "Ws", get(p + "Ws", lambda: xav(H, L)), True)
            self._tensor(p + "a1s", get(p + "a1s", lambda: xav(L, 1)), True)
            self._tensor(p + "a2s", get(p + "a2s", lambda: xav(L, 1)), True)
            self._tensor(p + "scale", get(p + "scale",
                                           lambda f=F[k]: np.zeros(f)), True)
            self._tensor(p + "bias", get(p + "bias",
                                         lambda f=F[k]: np.zeros(f)), True)
            self._tensor(p + "lth", get(p + "lth",
                                        lambda f=F[k]: np.zeros(f)), True)
        self._tensor("vrepr", get("vrepr", lambda: np.zeros((self.V, L))), True)
        for name, shp in (("gWl", (L, L)), ("gWs", (L, L))):
            self._tensor(name, get(name, lambda: lin(L, L)[0]), True)
        for name in ("gbl", "gbs"):
            self._tensor(name, get(name, lambda: lin(L, L)[1][:L]), True)
        for name, shp in (("dW0", (L, hd)), ("dW1", (hd, hd)),
                          ("dW2", (hd, K))):
            self._tensor(name, get(name, lambda w=shp: lin(w[0], w[1])[0]), True)
        for name, n in (("db0", hd), ("db1", hd), ("db2", K)):
            self._tensor(name, get(name, lambda m=n: np.zeros(m)), True)

    def _encoder_graph(self, adj, k):
        m = len(adj)
        gi, gj = np.divmod(np.flatnonzero(adj > 0), m)
        # An edge j -> i carries the attention row i gives column j.
        return self._graph(gj.astype(np.uint32), gi.astype(np.uint32), m,
                           f"s{k}"), int(gi.size)

    @staticmethod
    def _attention_shapes(tag, m, nx, e):
        return {f"xp{tag}": (m, nx), f"a1h{tag}": (m,), f"a2h{tag}": (m,),
                f"s{tag}": (e,), f"mx{tag}": (m,), f"ex{tag}": (e,),
                f"den{tag}": (m,), f"att{tag}": (e,)}

    def _mk_modalities(self, x, rep, adj, seed, dropout, sp_edges, draws):
        if draws is None:
            rng = np.random.RandomState(seed + 11)
        self.enc, self.inp, self.sp = [], [], []
        for k in range(self.K):
            p, m, b, F, R = f"k{k}_", self.M[k], self.batch, self.F[k], self.R[k]
            H, L = self.shape[f"k{k}_W0"][1], self.shape[f"k{k}_Wl"][1]
            xa = np.ascontiguousarray(x[k], np.float32)
            adjk = np.asarray(adj[k], np.float32)
            if sp_edges is None:
                pos, neg = _graph_host._spatial_edges(adjk, seed + 100 + k)
                ssp, dsp = (np.concatenate([pos[:, 0], neg[:, 0]]),
                            np.concatenate([pos[:, 1], neg[:, 1]]))
                ypair = np.concatenate([np.ones(pos.shape[0]),
                                        np.zeros(neg.shape[0])]).astype(np.float32)
            else:
                ssp, dsp, ypair = (np.asarray(a) for a in sp_edges[k])
                ypair = ypair.astype(np.float32)
            sp = np.stack([ssp, dsp], 1).astype(np.int64)
            ep, en = int((ypair > 0.5).sum()), int((ypair <= 0.5).sum())
            G, e = self._encoder_graph(adjk, k)
            ng = max(1, min(65535, ep + en))
            src2 = np.concatenate([sp[:, 0], sp[:, 1]])
            dst2 = np.concatenate([sp[:, 1], sp[:, 0]])
            pd2 = np.argsort(dst2, kind="stable")
            G2 = self._graph(src2.astype(np.uint32), dst2.astype(np.uint32),
                             m, f"p{k}")
            if draws is None:
                eps_np = rng.randn(m, L).astype(np.float32)
                dm_np = ((rng.rand(m, H) < 1.0 - dropout).astype(np.float32)
                         / (1.0 - dropout))
            else:
                eps_np, dm_np = draws["eps"][k], draws["dm"][k]
            self.inp.append({"eps": eps_np, "dm": dm_np})
            self.sp.append((sp[:, 0], sp[:, 1], ypair, ep, en))
            extra = {
                "perm2": (pd2 % sp.shape[0]).astype(np.uint32),
                "eps": eps_np,
                "dm": dm_np,
                # nbdec reads only the transposed counts.
                "xT": np.ascontiguousarray(xa.T),
                "lv": xa.sum(1).astype(np.float32),
                "rep": np.asarray(rep[k], np.float32),
                "sp_src": sp[:, 0].astype(np.uint32),
                "sp_dst": sp[:, 1].astype(np.uint32),
                "sp_y": ypair,
                "sp_sg": np.ones(ep + en, np.float32),
                "idx": self.idx[k],
                "pm": self.pmsk[:, k].copy(),
            }
            for nm, arr in extra.items():
                self._up(p + nm, arr)
            # activations, forward caches, backward temps
            shapes = {"usamp": (b, L), "out0": (m, H), "lk0": (m, H),
                      "xh0": (m, H), "bn0": (m, H), "h": (m, H),
                      "loc": (m, L), "pre": (m, L), "std": (m, L), "z": (m, L),
                      "dz": (m, L), "dloc": (m, L), "dstd": (m, L),
                      "dpre": (m, L), "dh": (m, H), "dbn": (m, H),
                      "bnstat": (2 * H,),
                      "klp": (0,), "sp_dco": (ep + en,),
                      "sp_att": (2 * (ep + en),), "sp_part": (2 * ng,),
                      "egrad": (m, L),
                      "vsub": (F, L), "gT": (F, b), "scl": (F,), "lgT": (F, b),
                      "pT": (F, b), "dmu": (F, b), "ds0": (F, b), "ds": (F, b),
                      "dsc": (F,), "db": (F,), "dlth": (F,), "nllp": (F,),
                      "dusamp": (b, L), "dvsub": (F, L)}
            for tag, nx in (("0", H), ("l", L), ("s", L)):
                shapes.update(self._attention_shapes(tag, m, nx, e))
                shapes.update({
                    f"datt{tag}": (e,), f"dxp{tag}": (m, nx),
                    f"dden{tag}": (m,), f"duu{tag}": (e,),
                    f"dus{tag}": (m,), f"dud{tag}": (m,)})
            for nm, shp in shapes.items():
                if nm == "klp":
                    shp = (self.dev.grid(m * L)[0],)
                self._buf(p + nm, shp)
            self.dim[k] = {"m": m, "b": b, "F": F, "R": R, "H": H, "L": L,
                           "e": e, "npairs": ep + en, "ng": ng, "ep": ep,
                           "en": en, "G": G, "G2": G2}

    def _build_guidance(self, src, dst, norm, sign, y):
        before = set(self.named)
        att = np.asarray(sign, np.float64) * np.asarray(norm, np.float64)
        pd = np.argsort(dst, kind="stable")
        pdr = np.argsort(src, kind="stable")
        s2 = np.concatenate([src, dst])
        t2 = np.concatenate([dst, src])
        pd2 = np.argsort(t2, kind="stable")
        self.Ggf = self._graph(np.asarray(src, np.uint32),
                               np.asarray(dst, np.uint32), self.V, "gf")
        self.Ggr = self._graph(np.asarray(dst, np.uint32),
                               np.asarray(src, np.uint32), self.V, "gr")
        self.Gg2 = self._graph(np.asarray(s2, np.uint32),
                               np.asarray(t2, np.uint32), self.V, "g2")
        extra = {
            "src": np.asarray(src, np.uint32),
            "dst": np.asarray(dst, np.uint32),
            "sg": np.asarray(sign, np.float32),
            # only the fallback loss target; the edge set the loss reads is
            # `loss_edges` when one was given
            "y": (np.asarray(y, np.float32) if y is not None
                  else np.zeros(src.size, np.float32)),
            "att": att.astype(np.float32)[pd],
            "att_rev": np.ascontiguousarray(att.astype(np.float32)[pdr]),
            "perm2": (pd2 % src.size).astype(np.uint32),
        }
        for nm, arr in extra.items():
            self._up("gd_" + nm, arr)
        keys = self.named.keys() - before
        return _Guidance(self.Ggf, self.Ggr, self.Gg2, att.astype(np.float32),
                         {k: self.named[k] for k in keys},
                         {k: self.bshape[k] for k in keys if k in self.bshape})

    def _mk_guidance(self, src, dst, norm, sign, y, seed, cache, draws):
        p = "gd_"
        L = self.shape["vrepr"][1]
        self.gsrc = src, dst, norm, sign, y
        self.npos = int((np.asarray(y) > 0.5).sum()) if y is not None else 0
        self.nneg = int(src.size - self.npos) if y is not None else 0
        self.gng = max(1, min(65535, src.size))
        if cache is None:
            cache = self._build_guidance(src, dst, norm, sign, y)
        else:
            self.named.update(cache.buffers)
            self.bshape.update(cache.shapes)
        self.guidance_cache = cache
        self.Ggf, self.Ggr, self.Gg2 = cache.forward, cache.reverse, cache.doubled
        self.gatt = cache.attention
        # Trainer already supplies the keyed draws. Standalone steps draw locally.
        self.ginp = {"eps": (np.random.RandomState(seed).randn(self.V, L)
                             .astype(np.float32) if draws is None else draws["geps"])}
        self._up("gd_eps", self.ginp["eps"])
        for nm, shp in (("ptr", (self.V, L)), ("loc", (self.V, L)),
                        ("std", (self.V, L)), ("pre", (self.V, L)),
                        ("v", (self.V, L)), ("dv", (self.V, L)),
                        ("dloc", (self.V, L)), ("dstd", (self.V, L)),
                        ("dpre", (self.V, L)), ("dptr", (self.V, L)),
                        ("dco", (src.size,)), ("att2", (2 * src.size,)),
                        ("part", (2 * self.gng,)), ("grad", (self.V, L)),
                        ("dvrepr", (self.V, L)),
                        ("klp", (self.dev.grid(self.V * L)[0],))):
            self._buf(p + nm, shp)

    def _mk_loss_edges(self, src, dst, weight, sign):
        """The minibatch graph the ``v2g`` Bernoulli loss reads.

        Upstream's ``eidx``/``ewt``/``esgn`` (stamo.py 405): ``weight`` is the
        target ``log_prob`` reads, 1 for a drawn edge and 0 for a negative, and
        ``sign`` is the edge's sign.  The reverse graph and the destination
        permutation are the loss side's own: the gradient it produces flows
        into the same ``gd_v`` the encoder's sample lives in, so nothing is
        shared with the encoder's edge arrays but the vertices.
        """
        p = "gl_"
        L = self.shape["vrepr"][1]
        lsrc, ldst, lwt, lsg = (np.asarray(a) for a in (src, dst, weight, sign))
        hi = int(max(lsrc.max(), ldst.max())) if lsrc.size else -1
        if hi >= self.V:
            raise ValueError(f"loss edge vertex {hi} is outside guidance "
                             f"graph V={self.V}")
        self.EL = int(lsrc.size)
        self.lnpos = int((lwt > 0.5).sum())
        self.lnneg = self.EL - self.lnpos
        self.lng = max(1, min(65535, self.EL))
        s2 = np.concatenate([lsrc, ldst])
        t2 = np.concatenate([ldst, lsrc])
        pd2 = np.argsort(t2, kind="stable")
        self.Gg2l = self._graph(np.asarray(s2, np.uint32),
                                np.asarray(t2, np.uint32), self.V, "gl2")
        extra = {
            "src": lsrc.astype(np.uint32),
            "dst": ldst.astype(np.uint32),
            "sg": lsg.astype(np.float32),
            "y": lwt.astype(np.float32),
            "perm2": (pd2 % max(self.EL, 1)).astype(np.uint32),
        }
        for nm, arr in extra.items():
            self._up(p + nm, arr)
        for nm, shp in (("dco", (self.EL,)), ("att2", (2 * self.EL,)),
                        ("part", (2 * self.lng,)), ("grad", (self.V, L))):
            self._buf(p + nm, shp)
        self.loss_edges = (lsrc, ldst, lwt, lsg)

    def _seed_opt_state(self, state):
        for name, arr in state.items():
            if name not in self.p:
                raise KeyError(f"opt_state has {name!r}, which is not a "
                               f"parameter of this step")
            a = np.ascontiguousarray(np.asarray(arr, np.float32))
            if a.shape != self.shape[name]:
                raise ValueError(f"opt_state[{name!r}] is {a.shape}, the "
                                 f"parameter is {self.shape[name]}")
            self.dev.queue.write_buffer(self.sq["sq_" + name], 0,
                                        a.tobytes())

    def _mk_disc(self, L, hd, seed, dropout, draws):
        p = "du_"
        self.Hd = hd
        n = self.K * self.batch
        self.du_n = n
        if draws is None:
            rng = np.random.RandomState(seed)
            self.du_mask = [
                (rng.rand(n, hd) < 1.0 - dropout).astype(np.float32)
                / (1.0 - dropout) for _ in range(2)]
        else:
            self.du_mask = draws["dum"]
        self._up(p + "dm0", self.du_mask[0])
        self._up(p + "dm1", self.du_mask[1])
        self._up(p + "y", np.concatenate(
            [np.full(self.batch, k) for k in range(self.K)]).astype(np.uint32))
        self.du_blk = {}
        for k in range(self.K):
            ar = np.arange(k * self.batch, (k + 1) * self.batch).astype(np.uint32)
            self.du_blk[k] = self._up(p + f"blk{k}", ar)
        # the first `batch` rows of a modality's latent, for `srow`: the
        # discriminator reads `loc[:batch]`, so its gradient lands there only
        self._up(p + "row", np.arange(self.batch).astype(np.uint32))
        for nm, shp in (("ucat", (n, L)), ("pre0", (n, hd)), ("h0", (n, hd)),
                        ("d0", (n, hd)), ("pre1", (n, hd)), ("h1", (n, hd)),
                        ("d1", (n, hd)), ("logits", (n, self.K)),
                        ("dlog", (n, self.K)), ("dl2", (n, self.K)),
                        ("pl", (n,)),
                        ("dd0", (n, hd)), ("dd1", (n, hd)), ("dh0", (n, hd)),
                        ("dh1", (n, hd)), ("dloc", (n, L)),
                        ("ducat", (self.batch, L))):
            self._buf(p + nm, shp)

    def _mk_cos(self):
        p, b = "cs_", self.batch
        L = self.shape["vrepr"][1]
        self._buf(p + "mean", (b, L))
        self._buf(p + "dmean", (b, L))
        den = self.pmsk.sum(1).astype(np.float32)
        self.den = den
        self.sel = []
        for k in range(self.K):
            sel = np.flatnonzero(self.pmsk[:, k] > 0).astype(np.uint32)
            self.sel.append(sel)
            s = max(1, sel.size)
            self._up(p + f"sel{k}", sel if sel.size else np.zeros(1, np.uint32))
            for nm, shp in ((f"xg{k}", (s, L)), (f"yg{k}", (s, L)),
                            (f"dxg{k}", (s, L)), (f"dyg{k}", (s, L)),
                            (f"part{k}", (s,))):
                self._buf(p + nm, shp)
            # pmsk[:, k] / (number of modalities this row is in): the paired
            # mean's weight, and the same weight back-propagates to modality k
            wj = self.pmsk[:, k] / np.maximum(den, 1.0)
            self._up(p + f"w{k}", wj.astype(np.float32))

    def _mk_noise(self, noise):
        self.noise = None
        if noise is not None:
            a = np.ascontiguousarray(noise, np.float32)
            self._up("du_noise", a)
            self.noise = a

    def _graph(self, src, dst, n, prefix):
        g = Graph(self.dev, src, dst, n)
        names = {}
        reg = {}
        for key, buf in g.b.items():
            names[key] = f"{prefix}_{key}"
            reg[names[key]] = buf
        self.dev.register(reg)
        self.named.update(reg)
        return names

    # ---- pass helpers ---------------------------------------------------
    def _scale(self, cp, src, dst, ln, b=1.0, c=1.0):
        g, s = self.dev.grid(ln)
        self.dev.dispatch(cp, "scale", [src, dst],
                          U(ln, fbits(b), fbits(c), s), g)

    def _mul(self, cp, a, b, o, ln):
        self.dev.dispatch(cp, "mul", [a, b, o], U(ln, self.dev.grid(ln)[1]),
                          self.dev.grid(ln)[0])

    # ---- the graph attention layer --------------------------------------
    def _layer(self, k, tag):
        p, m = f"k{k}_", self.dim[k]["m"]
        nx = {"0": self.dim[k]["H"], "l": self.dim[k]["L"],
              "s": self.dim[k]["L"]}[tag]
        nk = self.dim[k]["R"] if tag == "0" else self.dim[k]["H"]
        xin = p + ("rep" if tag == "0" else "h")
        w = {"0": "W0", "l": "Wl", "s": "Ws"}[tag]
        return {"p": p, "tag": tag, "m": m, "nx": nx, "nk": nk,
                "xin": xin, "W": p + w, "gW": "g_" + p + w,
                "a1": p + {"0": "a10", "l": "a1l", "s": "a1s"}[tag],
                "a2": p + {"0": "a20", "l": "a2l", "s": "a2s"}[tag],
                "G": self.dim[k]["G"]}
