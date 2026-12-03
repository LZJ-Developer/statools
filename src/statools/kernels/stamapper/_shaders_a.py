"""stamapper's head forward kernels: attention, message pass, LayerNorm
and the label-smoothed loss."""
from statools.kernels.stamapper._notes import HDR

# ------------------------------------------------------------------ shaders
# Every kernel that sweeps a buffer carries a grid stride in a uniform slot; a
# zero stride never advances the index and the queue stops silently, which
# core's dispatch already refuses for the slot it derives from "+ p.c".  The
# kernels below put their stride in p.c or p.d explicitly (see STRIDE_SLOT).

# per-node, per-head dot with the attention vector:
#   O[node*heads + h] = sum_c F[node*HC + h*C + c] * A[h*C + c]
SM_DOT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=C d=stride
@group(0) @binding(1) var<storage, read> F: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let hc = p.b * p.c;
  loop {
    if (i >= p.a * p.b) { break; }
    let node = i / p.b;
    let h = i % p.b;
    var acc: f32 = 0.0;
    var c: u32 = 0u;
    loop {
      if (c >= p.c) { break; }
      acc = acc + F[node * hc + h * p.c + c] * A[h * p.c + c];
      c = c + 1u;
    }
    O[i] = acc;
    i = i + p.d;
  }
}
"""

# S[e,h] = leaky_relu(EL[src_e,h] + ER[dst_e,h], 0.2), attn_type='add'
SM_SCORE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=edges b=heads c=stride
@group(0) @binding(1) var<storage, read> EL: array<f32>;
@group(0) @binding(2) var<storage, read> ER: array<f32>;
@group(0) @binding(3) var<storage, read> SRC: array<u32>;
@group(0) @binding(4) var<storage, read> DST: array<u32>;
@group(0) @binding(5) var<storage, read_write> S: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let e = i / p.b;
    let h = i % p.b;
    let u = EL[SRC[e] * p.b + h] + ER[DST[e] * p.b + h];
    S[i] = select(0.2 * u, u, u > 0.0);
    i = i + p.c;
  }
}
"""

# MX[dst,h] = max over the in-edges of dst of S[e,h]      (torch's softmax shift)
SM_MX = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=stride
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read_write> MX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let n = i / p.b;
    let h = i % p.b;
    var m: f32 = -1e30;
    var e: u32 = R0[n];
    loop {
      if (e >= R1[n]) { break; }
      m = max(m, S[e * p.b + h]);
      e = e + 1u;
    }
    MX[i] = m;
    i = i + p.c;
  }
}
"""

SM_EX = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=edges b=heads c=stride
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> MX: array<f32>;
@group(0) @binding(3) var<storage, read> DST: array<u32>;
@group(0) @binding(4) var<storage, read_write> EX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let e = i / p.b;
    let h = i % p.b;
    EX[i] = exp(S[i] - MX[DST[e] * p.b + h]);
    i = i + p.c;
  }
}
"""

# DEN[dst,h] = sum over the in-edges of dst of EX[e,h]
SM_DEN = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=stride
@group(0) @binding(1) var<storage, read> EX: array<f32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read_write> DN: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let n = i / p.b;
    let h = i % p.b;
    var acc: f32 = 0.0;
    var e: u32 = R0[n];
    loop {
      if (e >= R1[n]) { break; }
      acc = acc + EX[e * p.b + h];
      e = e + 1u;
    }
    DN[i] = acc;
    i = i + p.c;
  }
}
"""

SM_ATT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=edges b=heads c=stride
@group(0) @binding(1) var<storage, read> EX: array<f32>;
@group(0) @binding(2) var<storage, read> DN: array<f32>;
@group(0) @binding(3) var<storage, read> DST: array<u32>;
@group(0) @binding(4) var<storage, read_write> AT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let e = i / p.b;
    let h = i % p.b;
    AT[i] = EX[i] / max(DN[DST[e] * p.b + h], 1e-30);
    i = i + p.c;
  }
}
"""

# O[dst,c] = (1/heads) * sum_h sum_{e->dst} AT[e,h] * F[src_e, h*C + c]
SM_MSG = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=C d=ff(1/heads) e=stride
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<storage, read> SRC: array<u32>;
@group(0) @binding(4) var<storage, read> R0: array<u32>;
@group(0) @binding(5) var<storage, read> R1: array<u32>;
@group(0) @binding(6) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let hc = p.b * p.c;
  loop {
    if (i >= p.a * p.c) { break; }
    let n = i / p.c;
    let c = i % p.c;
    var acc: f32 = 0.0;
    var e: u32 = R0[n];
    loop {
      if (e >= R1[n]) { break; }
      var h: u32 = 0u;
      loop {
        if (h >= p.b) { break; }
        acc = acc + AT[e * p.b + h] * F[SRC[e] * hc + h * p.c + c];
        h = h + 1u;
      }
      e = e + 1u;
    }
    O[i] = ff(p.d) * acc;
    i = i + p.e;
  }
}
"""

# LayerNorm over the class axis, affine, eps=1e-5.  Writes the normalised input
# (for the backward), the normed output Z and the biased output with the head's
# out_bias folded in -- one pass, no separate bias kernel to sequence.
SM_LN = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=rows b=cols c=ff(eps) d=stride
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read> GAM: array<f32>;
@group(0) @binding(3) var<storage, read> BET: array<f32>;
@group(0) @binding(4) var<storage, read> BS: array<f32>;
@group(0) @binding(5) var<storage, read_write> XH: array<f32>;
@group(0) @binding(6) var<storage, read_write> Z: array<f32>;
@group(0) @binding(7) var<storage, read_write> Y: array<f32>;
@group(0) @binding(8) var<storage, read_write> RSTD: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let base = i * p.b;
    var sum: f32 = 0.0;
    var c: u32 = 0u;
    loop {
      if (c >= p.b) { break; }
      sum = sum + V[base + c];
      c = c + 1u;
    }
    let mean = sum / f32(p.b);
    var vv: f32 = 0.0;
    c = 0u;
    loop {
      if (c >= p.b) { break; }
      let d = V[base + c] - mean;
      vv = vv + d * d;
      c = c + 1u;
    }
    vv = vv / f32(p.b);
    let rstd = 1.0 / sqrt(vv + ff(p.c));
    c = 0u;
    loop {
      if (c >= p.b) { break; }
      let xh = (V[base + c] - mean) * rstd;
      XH[base + c] = xh;
      Z[base + c] = xh * GAM[c] + BET[c];
      Y[base + c] = xh * GAM[c] + BET[c] + BS[c];
      c = c + 1u;
    }
    RSTD[i] = rstd;
    i = i + p.d;
  }
}
"""

# dx for LayerNorm: dxhat = dy*gamma,
#   dx = rstd * (dxhat - mean(dxhat) - xhat * mean(dxhat*xhat))
SM_LNB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=rows b=cols c=stride
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> XH: array<f32>;
@group(0) @binding(3) var<storage, read> RSTD: array<f32>;
@group(0) @binding(4) var<storage, read> GAM: array<f32>;
@group(0) @binding(5) var<storage, read_write> DX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let base = i * p.b;
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var c: u32 = 0u;
    loop {
      if (c >= p.b) { break; }
      let d = DY[base + c] * GAM[c];
      s1 = s1 + d;
      s2 = s2 + d * XH[base + c];
      c = c + 1u;
    }
    s1 = s1 / f32(p.b);
    s2 = s2 / f32(p.b);
    let rstd = RSTD[i];
    c = 0u;
    loop {
      if (c >= p.b) { break; }
      DX[base + c] = rstd * (DY[base + c] * GAM[c] - s1
                             - XH[base + c] * s2);
      c = c + 1u;
    }
    i = i + p.c;
  }
}
"""

# The vec4 forms of the two above. Same three passes, same add order per
# column, so bitwise the same numbers -- one thread still owns a whole row, but
# it moves 16 bytes per load and stores 16 bytes per store instead of 4, and the
# row walk stops being 512 dependent scalar loads. These rows are the layer's
# widest channel count and the forward writes three of them.
SM_LN_V = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=rows b=cols/4 c=ff(eps) d=stride
@group(0) @binding(1) var<storage, read> V: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> GAM: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> BET: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> BS: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> XH: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> Z: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> Y: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> RSTD: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let base = i * p.b;
    let n = f32(p.b * 4u);
    var sum: f32 = 0.0;
    var j: u32 = 0u;
    loop {
      if (j >= p.b) { break; }
      let v = V[base + j];
      sum = sum + v.x;
      sum = sum + v.y;
      sum = sum + v.z;
      sum = sum + v.w;
      j = j + 1u;
    }
    let mean = sum / n;
    var vv: f32 = 0.0;
    j = 0u;
    loop {
      if (j >= p.b) { break; }
      let v = V[base + j];
      let d = v - vec4<f32>(mean);
      vv = vv + d.x * d.x;
      vv = vv + d.y * d.y;
      vv = vv + d.z * d.z;
      vv = vv + d.w * d.w;
      j = j + 1u;
    }
    vv = vv / n;
    let rstd = 1.0 / sqrt(vv + ff(p.c));
    j = 0u;
    loop {
      if (j >= p.b) { break; }
      let xh = (V[base + j] - vec4<f32>(mean)) * vec4<f32>(rstd);
      let z = xh * GAM[j] + BET[j];
      XH[base + j] = xh;
      Z[base + j] = z;
      Y[base + j] = z + BS[j];
      j = j + 1u;
    }
    RSTD[i] = rstd;
    i = i + p.d;
  }
}
"""

SM_LNB_V = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=rows b=cols/4 c=stride
@group(0) @binding(1) var<storage, read> DY: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> XH: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> RSTD: array<f32>;
@group(0) @binding(4) var<storage, read> GAM: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> DX: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let base = i * p.b;
    let n = f32(p.b * 4u);
    var s1: f32 = 0.0;
    var s2: f32 = 0.0;
    var j: u32 = 0u;
    loop {
      if (j >= p.b) { break; }
      let d = DY[base + j] * GAM[j];
      let xh = XH[base + j];
      s1 = s1 + d.x;
      s2 = s2 + d.x * xh.x;
      s1 = s1 + d.y;
      s2 = s2 + d.y * xh.y;
      s1 = s1 + d.z;
      s2 = s2 + d.z * xh.z;
      s1 = s1 + d.w;
      s2 = s2 + d.w * xh.w;
      j = j + 1u;
    }
    s1 = s1 / n;
    s2 = s2 / n;
    let rstd = vec4<f32>(RSTD[i]);
    j = 0u;
    loop {
      if (j >= p.b) { break; }
      let d = DY[base + j] * GAM[j];
      DX[base + j] = rstd * (d - vec4<f32>(s1)
                             - XH[base + j] * vec4<f32>(s2));
      j = j + 1u;
    }
    i = i + p.c;
  }
}
"""

# LabelSmoothingCrossEntropy, mean reduction, weighted NLL.  One thread per row;
# ROWL[row] = term1 + term2 and DLOGIT is the gradient row.  MSK[i] is 1 for the
# rows in the current batch and 0 elsewhere, so a minibatch step zeroes the
# rows DGL's neighbour sampler would not have put in the graph; f is the row
# count and d the weight sum over the same rows (upstream's two normalisers,
# taken over the batch).
SM_LSCE = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a=rows b=cols c=ff(eps) d=ff(W) e=stride f=ff(n)
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> Y: array<u32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read_write> DS: array<f32>;
@group(0) @binding(5) var<storage, read_write> ROWL: array<f32>;
@group(0) @binding(6) var<storage, read> MSK: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let base = i * p.b;
    let yi = Y[i];
    var m: f32 = -1e30;
    var c: u32 = 0u;
    loop {
      if (c >= p.b) { break; }
      m = max(m, S[base + c]);
      c = c + 1u;
    }
    var s: f32 = 0.0;
    c = 0u;
    loop {
      if (c >= p.b) { break; }
      s = s + exp(S[base + c] - m);
      c = c + 1u;
    }
    let lse = m + log(s);
    let eps = ff(p.c);
    let nf = ff(p.f);
    let cf = f32(p.b);
    let wy = W[yi];
    let wn = wy / ff(p.d);
    let keep = MSK[i];
    // sum_c (-log p_c) = C*lse - sum_c logit_c
    var suml: f32 = 0.0;
    c = 0u;
    loop {
      if (c >= p.b) { break; }
      suml = suml + S[base + c];
      c = c + 1u;
    }
    let t1 = eps / (cf * nf) * (cf * lse - suml);
    let t2 = (1.0 - eps) * wn * (lse - S[base + yi]);
    ROWL[i] = keep * (t1 + t2);
    c = 0u;
    loop {
      if (c >= p.b) { break; }
      let q = exp(S[base + c] - lse);
      var hot: f32 = 0.0;
      if (c == yi) { hot = 1.0; }
      DS[base + c] = keep * (eps / nf * (q - 1.0 / cf)
                             + (1.0 - eps) * wn * (q - hot));
      c = c + 1u;
    }
    i = i + p.e;
  }
}
"""
