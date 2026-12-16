"""Cross-section triplet loss. Each section keeps its own attention graph."""

import numpy as np

from statools.kernels.core import U, fbits
from statools.kernels.stadiffuser._mlp_shaders import elementwise
from statools.kernels.stadiffuser._notes import HDR1


def mutual(a, b, k=15):
    """Nearest mutual neighbour per anchor, including ties at rank k."""
    if not 1 <= k <= min(len(a), len(b)):
        raise ValueError("invalid mutual neighbour count")
    x, y = a.astype(float), b.astype(float)
    d = (x * x).sum(1)[:, None] + (y * y).sum(1) - 2 * (x @ y.T)
    d = np.maximum(d, 0)
    r = np.partition(d, k - 1, 1)[:, k - 1, None]
    c = np.partition(d, k - 1, 0)[k - 1]
    d[(d > r) | (d > c)] = np.inf
    i = np.flatnonzero(np.isfinite(d.min(1)))
    return i, d[i].argmin(1)


_COMMON = (
    HDR1
    + """
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage,read> A: array<f32>;
@group(0) @binding(2) var<storage,read> B: array<f32>;
@group(0) @binding(3) var<storage,read> T: array<u32>;
"""
)
_SHADERS = {
    "sd_dist": _COMMON
    + """
@group(0) @binding(4) var<storage,read_write> D: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  for(var i=g.x; i<p.a; i+=p.b){
    var u=0.; var v=0.;
    for(var j=0u; j<p.c; j++){
      let a=A[T[3*i]*p.c+j];
      let x=a-B[T[3*i+1]*p.c+j]+1e-6;
      let y=a-A[T[3*i+2]*p.c+j]+1e-6;
      u+=x*x; v+=y*y;
    }
    u=sqrt(u); v=sqrt(v);
    let loss=max(0.,u-v+1.);
    let scale=select(0.,ff(p.d),loss>0.);
    D[i]=vec4(scale/max(u,1e-20),scale/max(v,1e-20),loss,0.);
  }
}
""",
    "sd_triplet": _COMMON
    + """
@group(0) @binding(4) var<storage,read> D: array<vec4<f32>>;
@group(0) @binding(5) var<storage,read> R: array<u32>;
@group(0) @binding(6) var<storage,read> I: array<u32>;
@group(0) @binding(7) var<storage,read_write> X: array<f32>;
@group(0) @binding(8) var<storage,read_write> Y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  for(var i=g.x; i<p.a; i+=p.b){
    let row=i/p.c; let j=i%p.c;
    var grad=0.;
    for(var h=R[row]; h<R[row+1]; h++){
      let t=I[h]/3; let role=I[h]%3;
      let a=A[T[3*t]*p.c+j];
      let x=(a-B[T[3*t+1]*p.c+j]+1e-6)*D[t].x;
      let y=(a-A[T[3*t+2]*p.c+j]+1e-6)*D[t].y;
      grad+=select(select(y,-x,role==1),x-y,role==0);
    }
    if(i<p.d){ X[i]=grad; }else{ Y[i-p.d]=grad; }
  }
}
""",
    "sd_pair_mean": elementwise("B", "A", "A[i]=(A[i]+B[i])*.5;"),
}


class Pair:
    """One adjacent pair, with at most one triplet per left spot."""

    def __init__(self, a, b):
        dev = a.dev
        if (
            a is b
            or dev is not b.dev
            or a.L != b.L
            or a.shape != b.shape
            or any(a.b["w:" + k] is not b.b["w:" + k] for k in a.keys)
        ):
            raise ValueError("expected two sections sharing the same parameters")
        for name, code in _SHADERS.items():
            if name not in dev.pipe:
                dev.pipe[name] = dev.dev.create_compute_pipeline(
                    layout="auto",
                    compute={
                        "module": dev.dev.create_shader_module(code=code),
                        "entry_point": "main",
                    },
                )
        self.a, self.b = a, b
        for m in (a, b):
            if "triplet" not in m.b:
                m.b["triplet"] = dev.buf((m.n, m.L))
        self.work = {
            "T": dev.buf(3 * a.n),
            "D": dev.buf(4 * a.n),
            "R": dev.buf(a.n + b.n + 1),
            "I": dev.buf(3 * a.n),
        }

    def extra(self, i, j, n, weight):
        a, b = self.a, self.b
        dev = a.dev
        t = np.column_stack((i, j, n))
        if (
            t.shape[1] != 3
            or not 0 < len(t) <= a.n
            or t.dtype.kind not in "iu"
            or t.min() < 0
            or (t >= [a.n, b.n, a.n]).any()
            or not np.isfinite(weight)
        ):
            raise ValueError("invalid triplet batch")
        rows = (t.astype(np.int64) + [0, a.n, 0]).ravel()
        order = np.argsort(rows, kind="stable")
        ptr = np.r_[0, np.bincount(rows, minlength=a.n + b.n).cumsum()]
        for key, val in zip("TRI", (t, ptr, order)):
            dev.queue.write_buffer(self.work[key], 0, np.ascontiguousarray(val, np.uint32))
        scope = dict(self.work, A=a.b["n2E"], B=b.b["n2E"], X=a.b["triplet"], Y=b.b["triplet"])
        enc = dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        g, s = dev.grid(len(t))
        # Both complete backward passes are averaged before clipping.
        dev.dispatch(
            cp,
            "sd_dist",
            list("ABTD"),
            U(len(t), s, a.L, fbits(2 * weight / len(t))),
            g,
            scope=scope,
        )
        size = (a.n + b.n) * a.L
        g, s = dev.grid(size)
        dev.dispatch(cp, "sd_triplet", list("ABTDRIXY"), U(size, s, a.L, a.n * a.L), g, scope=scope)
        cp.end()
        dev.submit(enc)

    def average(self):
        a, b = self.a, self.b
        enc = a.dev.create_command_encoder()
        cp = enc.begin_compute_pass()
        for k in a.keys:
            g, s = a.dev.grid(a.size[k])
            scope = {"A": a.b["g:" + k], "B": b.b["g:" + k]}
            a.dev.dispatch(cp, "sd_pair_mean", ["B", "A"], U(a.size[k], s), g, scope=scope)
        cp.end()
        a.dev.submit(enc)

    def release(self):
        self.a.dev.forget_buffers({id(buf) for buf in self.work.values()})
        for buf in self.work.values():
            buf.destroy()
        self.work.clear()
