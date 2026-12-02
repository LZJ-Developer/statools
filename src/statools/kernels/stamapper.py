"""stamapper's ``CGGCNet`` on the wgpu path: the cell-gene embedding layer,
the shared relational hidden block, and the 12-head GAT classifier over
``gene --expressed_by--> cell`` with the label-smoothed class-weighted
cross-entropy that trains it.

The model is not an autoencoder.  What is here is every layer
``CGGCNet.forward`` calls: the embedding layer, the shared relational hidden
block, and the attention classifier, composable as ``CGGC`` for one
forward/backward/Adam step, or usable one at a time.  The head's docstring
below is the original tracer's and is kept; the layer-by-layer provenance and
the parts still missing are at the bottom.

Vendored definitions, from ``model/base_layers.py``, ``model/cggc.py``,
``model/hidden.py`` and ``model/heteroframe.py`` (upstream 28e0605; the
working tree only deletes dead code):

* ``_make_out_gat`` (cggc.py:341-377) builds one ``BaseMixConvLayer`` whose
  only relation is ``('gene', 'expressed_by', 'cell')`` -- ``rel_names_out`` in
  PARAMETERS.py:38 has no second entry, so the optional ``self_loop_cell`` GCN
  branch does not exist in a real run and is not built here.  Head parameters:
  ``n_heads=12``, ``feat_drop=0``, ``attn_drop=0.6`` (train mode only; this
  port's ``GATHead`` takes it as ``attn_dropout`` and draws a mask per
  forward), ``negative_slope=0.2``, ``residual=False``,
  ``activation=None``, ``attn_type='add'``, ``heads_fuse='mean'``,
  ``h_dim=self.out_dim`` so ``in_dim=out_dim=C``.
* ``GraphAttentionLayer`` (base_layers.py:467-635).  ``in_dim`` is a tuple, so
  the asymmetric branch runs and there are two weight matrices, ``fc_src`` and
  ``fc_dst``, each ``Linear(H, C*heads)``::

      Fg = h_gene (n_gene,H) @ W_src.T          W_src (C*heads, H)
      Fc = h_cell (n_cell,H) @ W_dst.T
      el[g,h] = sum_c Fg[g,h,c] * a_l[h,c]      a_l (1,heads,C)
      er[c,h] = sum_c Fc[c,h,c] * a_r[h,c]
      u[e,h]  = el[src_e,h] + er[dst_e,h]       attn_type='add'
      s[e,h]  = leaky_relu(u, 0.2)
      att[e,h] = exp(s - max_{e'->dst}) / sum_{e'->dst} exp(s - max)   per (dst,head)
      o[dst,c] = (1/heads) * sum_h sum_{e->dst} att[e,h] * Fg[src_e,h,c]

  The softmax is over the *expressed genes of each spot, per head*, and the
  heads are then averaged.  The score is a dot product in class space --
  ``a_l`` is ``(1,heads,C)``, not a scalar per head -- so this cannot be
  ``stagate_epoch.Epoch``'s attention (per-destination, single head, with a
  ``(H,)`` vector on each side).
* ``BaseMixConvLayer.apply_out`` (base_layers.py:165-176), in this order::

      z       = LayerNorm_C(o)        eps=1e-5, affine
      logits  = z + bias              out_bias=True
      (activation None, dropout 0)

* ``LabelSmoothingCrossEntropy.forward`` (model/loss.py:22-32)::

      loss = eps/C * mean_i sum_c (-log p_ic)
             + (1-eps) * sum_i w_{y_i} (-log p_{i,y_i}) / sum_i w_{y_i}

  Two different normalisers on purpose: the smoothing term is unweighted and
  divides by the row count, the NLL term is class-weighted and divides by the
  batch's weight sum.  ``F.cross_entropy`` treats its input as logits, so the
  gradient is, with ``q = softmax(logits)`` and ``W = sum_i w_{y_i}``::

      dlogit_ij = eps/n * (q_ij - 1/C)
                  + (1-eps) * w_{y_i}/W * (q_ij - 1{j == y_i})

  The smoothing term carries no class weight; folding ``w`` into it is the
  quiet shift this formula exists to avoid.

Reused from core: ``gemm``, ``colsum``, ``sumv``, ``mul``, the stride-checked
dispatch path.  New, and private to this module: the per-head edge softmax over
(E, heads) arrays, the head mean, LayerNorm forward/backward on the class axis
(core has only batch norm), and the two-normaliser loss.

The head has no ``(n, heads, C)`` PyTorch tensor either, but unlike stax's
heads -- which are separate full passes with one weight each -- the vendored
``fc`` produces all ``C*heads`` columns in one GEMM, so the natural layout is
one ``(n, heads*C)`` row-major matrix with head ``h`` in columns
``[h*C, (h+1)*C)``.  Every attention array is then ``(E or n, heads)``, and the
head mean is a factor ``1/heads`` folded into the message and score-backward
kernels.

The rest of ``CGGCNet.forward`` (cggc.py:187-210), in the order the forward
runs it, is added below:

* ``EmbedLayer`` is ``GeneralRGCLayer`` (base_layers.py:413-591) over the two
  relations ``_build_embed_layer`` gives it (cggc.py:306-324): ``express``
  (cell->gene) and ``self_loop_cell`` (cell->cell, upstream a sparse identity).
  Each relation has its own ``(n_feats, h_dim)`` weight, drawn
  ``xavier_uniform_(gain=sqrt(2))``; ``GraphConvLayer`` itself is built with
  ``weight=False`` (base_layers.py:495-497), so the weight arrives as the
  external ``mod_kwargs`` argument.  Aggregation is a sum over in-edges,
  normalised ``'right'`` (divided by the destination's in-degree, clamped to
  1) *after* the weight, and the relations are summed by
  ``HeteroGraphConv`` (heteroframe.py:116-183).  Then ``BaseMixConvLayer``'s
  ``apply_out`` order for this layer is LayerNorm -> bias -> LeakyReLU(0.05)
  (``GeneralRGCLayer.forward``'s ``_apply``, base_layers.py:573-584).  That
  LayerNorm exists because PARAMETERS.py:36 sets ``layernorm_ntypes`` to
  ``g.ntypes``; it is on both node types.
* ``HiddenBlock`` is ``HiddenRRGCN`` (hidden.py:94-265, selected because
  PARAMETERS.py:40 sets ``share_hidden_weights=True``): one
  ``BaseMixConvLayer`` (base_layers.py:49-173) with a ``GraphConvLayer``
  (base_layers.py:760-915) per relation from the five ``HiddenRRGCN`` names,
  applied ``num_hidden_layers=2`` times with the *same* weights
  (hidden.py:206-207).  ``share_layernorm=True`` and ``layernorm_ntypes``
  given means ``self.layernorms`` is ``None`` (hidden.py:200-204), so the only
  LayerNorm is ``apply_out``'s, on both node types.  ``GraphConvLayer`` with
  ``in_dim == out_dim`` aggregates first and multiplies afterwards; being
  linear, that is the same function as the embed layer's order, and this port
  uses one order for both (see ``_agg_order``).
* ``update()``/``apply()``: Adam from core, as the trainer builds it
  (utils/train.py:312-313, ``Adam(params, lr=3e-4, weight_decay=1e-2)``, no
  gradient clipping).  The three modules each keep their own moment buffers
  and step in ``CGGC.update`` with one encoder, the shape
  ``stagate_epoch.Epoch.apply`` has.  The clip slot is kept (``stat[2]``) and
  left at 1.0 because upstream never clips; a caller that wants a joint clip
  can write it there.

``CGGC`` composes the three in one device and one step: embed -> hidden (two
applications) -> head, with the head reading the hidden block's last output by
buffer name rather than copying it.

What this port still does NOT cover:

* the optional ``('cell','self_loop_cell','cell')`` GCN branch of the head.
  PARAMETERS.py:38 lists only ``expressed_by``, so it does not exist in a
  trained run; the code that would build it is the same ``GraphConvLayer``,
  now present in ``HiddenBlock``;
* dropout: ``dropout=0.2`` on both hidden applications and ``attn_drop=0.6``
  in the head are active in train mode upstream and are not modelled here, so
  the numbers below are the eval/zero-dropout model (the check's reference is
  written with the same convention);
* ``make_class_weights`` (utils/train.py:45-62): the check passes ``w`` in;
* the graph builder's nonzero-only edge set, the per-dataset z-scoring of the
  features, the minibatch sampler, and the training schedule (120-350
  epochs).
"""
import numpy as np

from statools.kernels.core import HDR, Device, U, fbits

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

# datt[e,h] = (1/heads) * sum_c dO[dst_e,c] * F[src_e, h*C + c]
SM_DATT = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=edges b=heads c=C d=ff(1/heads) e=stride
@group(0) @binding(1) var<storage, read> DO: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<storage, read> SRC: array<u32>;
@group(0) @binding(4) var<storage, read> DST: array<u32>;
@group(0) @binding(5) var<storage, read_write> DA: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let hc = p.b * p.c;
  loop {
    if (i >= p.a * p.b) { break; }
    let e = i / p.b;
    let h = i % p.b;
    var acc: f32 = 0.0;
    var c: u32 = 0u;
    loop {
      if (c >= p.c) { break; }
      acc = acc + DO[DST[e] * p.c + c] * F[SRC[e] * hc + h * p.c + c];
      c = c + 1u;
    }
    DA[i] = ff(p.d) * acc;
    i = i + p.e;
  }
}
"""

# SD[dst,h] = sum over the in-edges of dst of DATT[e,h] * AT[e,h].
# The softmax Jacobian's second term is sum(datt * att), NOT att * sum(datt):
#   att_e = ex_e / den,  d_ex_e = (datt_e - sum_e' datt_e' att_e') / den,
# so the product is inside the destination's reduction.
SM_SUMD = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=stride
@group(0) @binding(1) var<storage, read> DA: array<f32>;
@group(0) @binding(2) var<storage, read> AT: array<f32>;
@group(0) @binding(3) var<storage, read> R0: array<u32>;
@group(0) @binding(4) var<storage, read> R1: array<u32>;
@group(0) @binding(5) var<storage, read_write> SD: array<f32>;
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
      let j = e * p.b + h;
      acc = acc + DA[j] * AT[j];
      e = e + 1u;
    }
    SD[i] = acc;
    i = i + p.c;
  }
}
"""

# du[e,h] = (datt - sum(datt*att)[dst]) / den[dst] * ex * leaky'(u, 0.2)
SM_DU = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=edges b=heads c=stride
@group(0) @binding(1) var<storage, read> DA: array<f32>;
@group(0) @binding(2) var<storage, read> SD: array<f32>;
@group(0) @binding(3) var<storage, read> DN: array<f32>;
@group(0) @binding(4) var<storage, read> EX: array<f32>;
@group(0) @binding(5) var<storage, read> S: array<f32>;
@group(0) @binding(6) var<storage, read> DST: array<u32>;
@group(0) @binding(7) var<storage, read_write> DU: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let e = i / p.b;
    let h = i % p.b;
    let d = DST[e] * p.b + h;
    let den = max(DN[d], 1e-30);
    let dex = (DA[i] - SD[d]) / den;
    var dact: f32 = select(0.2, 1.0, S[i] > 0.0);
    DU[i] = dex * EX[i] * dact;
    i = i + p.c;
  }
}
"""

# dF[node, h*C+c] += DE[node,h] * A[h*C+c];  p.e=1 makes it an assignment
SM_DOTB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=C d=stride e=overwrite
@group(0) @binding(1) var<storage, read> DE: array<f32>;
@group(0) @binding(2) var<storage, read> A: array<f32>;
@group(0) @binding(3) var<storage, read_write> DF: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let hc = p.b * p.c;
  loop {
    if (i >= p.a * hc) { break; }
    let n = i / hc;
    let r = i % hc;
    let h = r / p.c;
    let c = r % p.c;
    var prev = DF[i];
    if (p.e == 1u) { prev = 0.0; }
    DF[i] = prev + DE[n * p.b + h] * A[h * p.c + c];
    i = i + p.d;
  }
}
"""

# ---- the three long reductions of the head's backward ---------------------
# dA, DE and dF each reduce over an axis that is 32,340 nodes or up to 12,440
# edges wide. One thread per output leaves that as a serial FADD chain with only
# a few thousand threads in flight: dA ran at 0.8 GFLOP/s and the three
# together were 26 ms of a 63 ms step. Each kernel therefore cuts its reduction
# axis into slices, one thread per (slice, output), and SUMSTACK sums the
# partials. At S=1 the partial *is* the destination, so that path is a plain
# serial sum with no stacking pass.

# dA[h*C+c] with the node axis split:
#   PART[s*HC + o] = sum_{n in [c*s/S, c*(s+1)/S)} DE[n*heads + h] * F[n*HC + o]
# A workgroup's 64 lanes take 64 consecutive outputs, so one node's F reads are
# a single contiguous run.
SM_DABS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=heads b=C c=nodes d=splits
@group(0) @binding(1) var<storage, read> DE: array<f32>;
@group(0) @binding(2) var<storage, read> F: array<f32>;
@group(0) @binding(3) var<storage, read_write> DA: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let hc = p.a * p.b;
  let wg = g.x / 64u;
  let s = wg % p.d;
  let o = (wg / p.d) * 64u + (g.x % 64u);
  if (o >= hc) { return; }
  let h = o / p.b;
  let n0 = (p.c * s) / p.d;
  let n1 = (p.c * (s + 1u)) / p.d;
  var acc: f32 = 0.0;
  for (var n: u32 = n0; n < n1; n = n + 1u) {
    acc = acc + DE[n * p.a + h] * F[n * hc + o];
  }
  DA[s * hc + o] = acc;
}
"""

# DE[node,h], edge axis split:
#   PART[s*node*heads + i] = sum over the s-th slice of the node's edge range.
SM_DES = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=splits d=indirect
@group(0) @binding(1) var<storage, read> DU: array<f32>;
@group(0) @binding(2) var<storage, read> IDX: array<u32>;
@group(0) @binding(3) var<storage, read> R0: array<u32>;
@group(0) @binding(4) var<storage, read> R1: array<u32>;
@group(0) @binding(5) var<storage, read_write> DE: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let nout = p.a * p.b;
  let wg = g.x / 64u;
  let s = wg % p.c;
  let o = (wg / p.c) * 64u + (g.x % 64u);
  if (o >= nout) { return; }
  let n = o / p.b;
  let h = o % p.b;
  let e0 = R0[n];
  let len = R1[n] - e0;
  let j0 = (len * s) / p.c;
  let j1 = (len * (s + 1u)) / p.c;
  var acc: f32 = 0.0;
  for (var j: u32 = j0; j < j1; j = j + 1u) {
    let e = e0 + j;
    var v = DU[e * p.b + h];
    if (p.d == 1u) { v = DU[IDX[e] * p.b + h]; }
    acc = acc + v;
  }
  DE[s * nout + o] = acc;
}
"""

# dF[node, h*C+c], edge axis split; the head-mean scale rides in p.e.
SM_DXFS = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=heads c=C d=splits e=ff(1/heads)
@group(0) @binding(1) var<storage, read> AT: array<f32>;
@group(0) @binding(2) var<storage, read> DO: array<f32>;
@group(0) @binding(3) var<storage, read> IDX: array<u32>;
@group(0) @binding(4) var<storage, read> DSTG: array<u32>;
@group(0) @binding(5) var<storage, read> R0: array<u32>;
@group(0) @binding(6) var<storage, read> R1: array<u32>;
@group(0) @binding(7) var<storage, read_write> DF: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let hc = p.b * p.c;
  let nout = p.a * hc;
  let wg = g.x / 64u;
  let s = wg % p.d;
  let o = (wg / p.d) * 64u + (g.x % 64u);
  if (o >= nout) { return; }
  let n = o / hc;
  let r = o % hc;
  let h = r / p.c;
  let c = r % p.c;
  let e0 = R0[n];
  let len = R1[n] - e0;
  let j0 = (len * s) / p.d;
  let j1 = (len * (s + 1u)) / p.d;
  var acc: f32 = 0.0;
  for (var j: u32 = j0; j < j1; j = j + 1u) {
    let e = e0 + j;
    acc = acc + AT[IDX[e] * p.b + h] * DO[DSTG[e] * p.c + c];
  }
  DF[s * nout + o] = ff(p.e) * acc;
}
"""

# OUT[n,c] = sum_{e in [R0[n],R1[n])} X[IDX[e], c]      (p.d=1: OUT += ...)
#
# One kernel covers all four edge sums around a relation: forward aggregation
# (destination ranges, IDX = source of each dst-sorted edge) and the backward's
# scatter to the source (source ranges, IDX = destination of each src-sorted
# edge).  Both are "sum the rows this node's edges point at", which is why
# they share it.  p.d=1 accumulates across the relations of one node type.
SM_RSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=width c=stride d=acc
@group(0) @binding(1) var<storage, read> IDX: array<u32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<f32>;
@group(0) @binding(5) var<storage, read_write> OUT: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a * p.b) { break; }
    let n = i / p.b;
    let c = i % p.b;
    var acc: f32 = 0.0;
    var e: u32 = R0[n];
    loop {
      if (e >= R1[n]) { break; }
      acc = acc + X[IDX[e] * p.b + c];
      e = e + 1u;
    }
    if (p.d == 1u) { acc = acc + OUT[i]; }
    OUT[i] = acc;
    i = i + p.c;
  }
}
"""

# The vec4 form of SM_RSUM: one thread sums four consecutive columns, so a load
# covers 16 bytes and the four accumulators are independent. Each column is
# still summed in edge order, so this is bitwise the scalar kernel's sum; what
# it buys is 4x fewer load instructions and 4x more bytes in flight per thread,
# which is what the wide-row relations run short of (152 destinations x 512
# columns over 1.9M edges is 3.9 GB of gather that should be L2-resident).
#
# p = nodes, width/4, stride, acc. The caller uses it only when width % 4 == 0.
SM_RSUM_V = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=nodes b=vec4 width c=stride d=acc
@group(0) @binding(1) var<storage, read> IDX: array<u32>;
@group(0) @binding(2) var<storage, read> R0: array<u32>;
@group(0) @binding(3) var<storage, read> R1: array<u32>;
@group(0) @binding(4) var<storage, read> X: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> OUT: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  let nv = p.b;
  loop {
    if (i >= p.a * nv) { break; }
    let n = i / nv;
    let q = i % nv;
    let e1: u32 = R1[n];
    var acc = vec4<f32>(0.0);
    var e: u32 = R0[n];
    // four loads per turn: the adds stay in edge order, the loads do not wait
    loop {
      if (e + 4u > e1) { break; }
      let a0 = X[IDX[e] * nv + q];
      let a1 = X[IDX[e + 1u] * nv + q];
      let a2 = X[IDX[e + 2u] * nv + q];
      let a3 = X[IDX[e + 3u] * nv + q];
      acc = acc + a0;
      acc = acc + a1;
      acc = acc + a2;
      acc = acc + a3;
      e = e + 4u;
    }
    loop {
      if (e >= e1) { break; }
      acc = acc + X[IDX[e] * nv + q];
      e = e + 1u;
    }
    if (p.d == 1u) { acc = acc + OUT[i]; }
    OUT[i] = acc;
    i = i + p.c;
  }
}
"""

# O[i] = (p.d=1 ? O[i] : 0) + A[i] * D[i / p.b]
# The right-degree normalisation of GraphConvLayer, and the same multiply the
# backward writes for d(aggregate) = dY / in-degree.  p.b is the row width.
SM_AXPYR = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=elements b=width c=stride d=acc
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> D: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let row = i / p.b;
    var prev: f32 = 0.0;
    if (p.d == 1u) { prev = O[i]; }
    O[i] = prev + A[i] * D[row];
    i = i + p.c;
  }
}
"""

# column sums with an accumulate flag: O[c] = (p.c=1 ? O[c] : 0) + sum_r M[r,c]
# core's ``colsum`` overwrites, and the hidden block's biases and LayerNorm
# parameters take a gradient from both of its two applications.
SM_CSUM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=rows b=cols c=acc
@group(0) @binding(1) var<storage, read> M: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.x >= p.b) { return; }
  var acc: f32 = 0.0;
  var r: u32 = li.x;
  loop {
    if (r >= p.a) { break; }
    acc = acc + M[r * p.b + wg.x];
    r = r + 64u;
  }
  t[li.x] = acc;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) { t[li.x] = t[li.x] + t[li.x + step]; }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x == 0u) {
    var prev: f32 = 0.0;
    if (p.c == 1u) { prev = O[wg.x]; }
    O[wg.x] = prev + t[0];
  }
}
"""

# LeakyReLU with the slope as a parameter: the embed and hidden layers use
# 0.05 (PARAMETERS.py:35), where the head's score kernel hard-codes 0.2.
SM_LKY = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=elements b=ff(slope) c=stride
@group(0) @binding(1) var<storage, read> V: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let v = V[i];
    O[i] = select(ff(p.b) * v, v, v > 0.0);
    i = i + p.c;
  }
}
"""

# Dropout mask, upstream's ``F.dropout(x, p, training)`` in eval-free form:
# M[i] = 1/keep where the draw is below ``keep`` and 0 elsewhere, so the mask
# is applied by two multiplies and read back by the backward of the same step.
# The draw is a counter-based hash of (seed, index): the seed is the step, so
# no stream has to be carried between a forward and its backward.
SM_DM = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;   // a=count b=seed c=stride d=ff(keep)
@group(0) @binding(1) var<storage, read_write> M: array<f32>;

// PCG's output permutation over a counter: three multiply-xors, no state.
fn sm_pcg(v: u32) -> u32 {
  let state = v * 747796405u + 2891336453u;
  let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let u = f32(sm_pcg(p.b ^ (i * 2654435761u))) / 4294967296.0;
    M[i] = select(0.0, 1.0 / ff(p.d), u < ff(p.d));
    i = i + p.c;
  }
}
"""

# d/dx leaky: DX = DY * (pre > 0 ? 1 : slope)
SM_LKYB = HDR + r"""
@group(0) @binding(0) var<uniform> p: P;      // a=elements b=ff(slope) c=stride
@group(0) @binding(1) var<storage, read> PRE: array<f32>;
@group(0) @binding(2) var<storage, read> DY: array<f32>;
@group(0) @binding(3) var<storage, read_write> DX: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    DX[i] = DY[i] * select(ff(p.b), 1.0, PRE[i] > 0.0);
    i = i + p.c;
  }
}
"""

SHADERS = {
    "sm_dot": SM_DOT, "sm_score": SM_SCORE, "sm_mx": SM_MX, "sm_ex": SM_EX,
    "sm_den": SM_DEN, "sm_att": SM_ATT, "sm_msg": SM_MSG, "sm_ln": SM_LN,
    "sm_lnb": SM_LNB, "sm_ln_v": SM_LN_V, "sm_lnb_v": SM_LNB_V,
    "sm_lsce": SM_LSCE, "sm_datt": SM_DATT,
    "sm_sumd": SM_SUMD, "sm_du": SM_DU, "sm_dotb": SM_DOTB,
    "sm_rsum": SM_RSUM, "sm_rsum_v": SM_RSUM_V,
    "sm_axpyr": SM_AXPYR, "sm_csum": SM_CSUM,
    "sm_lky": SM_LKY, "sm_lkyb": SM_LKYB, "sm_dm": SM_DM,
    "sm_dabs": SM_DABS, "sm_des": SM_DES, "sm_dxfs": SM_DXFS,
}

# The uniform slot each of this module's strided kernels keeps its grid stride
# in -- or, for the three split kernels, its split count.  A zero stride is not
# a validation error in WebGPU: the loop never advances and the queue stops with
# no kernel error; a zero split count fails the index arithmetic outright.
STRIDE_SLOT = {"sm_dot": 3, "sm_score": 2, "sm_mx": 2, "sm_ex": 2,
               "sm_den": 2, "sm_att": 2, "sm_msg": 4, "sm_ln": 3, "sm_lnb": 2,
               "sm_ln_v": 3, "sm_lnb_v": 2,
               "sm_lsce": 4, "sm_datt": 4, "sm_sumd": 2, "sm_du": 2,
               "sm_dotb": 3, "sm_dabs": 3, "sm_des": 2, "sm_dxfs": 3,
               "sm_rsum": 2, "sm_rsum_v": 2,
               "sm_axpyr": 2, "sm_lky": 2, "sm_lkyb": 2, "sm_dm": 2,
               # the core kernel this module drives with a stride of its own
               "mul": 1}


def _split_part(dev, dst, nout, splits):
    """Where a split reduction's partials go: the destination itself at S=1.

    Aliasing ``dst`` at S=1 is what keeps the split kernel's arithmetic the
    serial kernel's -- one partial written straight out, no stacking pass.
    """
    return dst if splits == 1 else dev.scratch(splits * nout)


def _split_reduce(dev, cp, part, dst, nout, splits, scope):
    """``dst[i] = sum_s part[s*nout + i]``, the core SUMSTACK."""
    if splits == 1:
        return
    groups, stride = dev.grid(nout)
    dev.dispatch(cp, "sumstack", [part, dst], U(nout, splits, stride), groups,
                 scope=scope)


def _ln(dev, cp, bufs, rows, cols, eps, scope):
    """Affine LayerNorm, ``bufs`` = [V, GAM, BET, BS, XH, Z, Y, RSTD].

    vec4 rows when the channel count allows it -- bitwise the same sums, four
    times fewer loads and stores. The scalar kernel keeps an odd width (the
    head's C can be anything).
    """
    groups, stride = dev.grid(rows)
    if cols % 4:
        dev.dispatch(cp, "sm_ln", bufs, U(rows, cols, fbits(eps), stride),
                     groups, scope=scope)
        return
    dev.dispatch(cp, "sm_ln_v", bufs, U(rows, cols // 4, fbits(eps), stride),
                 groups, scope=scope)


def _lnb(dev, cp, bufs, rows, cols, scope):
    """LayerNorm's dx, ``bufs`` = [DY, XH, RSTD, GAM, DX]."""
    groups, stride = dev.grid(rows)
    if cols % 4:
        dev.dispatch(cp, "sm_lnb", bufs, U(rows, cols, stride), groups,
                     scope=scope)
        return
    dev.dispatch(cp, "sm_lnb_v", bufs, U(rows, cols // 4, stride), groups,
                 scope=scope)


def _rsum(dev, cp, bufs, nodes, width, acc, scope):
    """Per-edge sum into a node, ``bufs`` = [IDX, R0, R1, X, OUT].

    vec4 across the row when the width allows it (bitwise the same per-column
    sums, four times fewer loads); the scalar kernel keeps the odd widths.
    """
    if width % 4:
        groups, stride = dev.grid(nodes * width)
        dev.dispatch(cp, "sm_rsum", bufs, U(nodes, width, stride, acc), groups,
                     scope=scope)
        return
    nv = width // 4
    groups, stride = dev.grid(nodes * nv)
    dev.dispatch(cp, "sm_rsum_v", bufs, U(nodes, nv, stride, acc), groups,
                 scope=scope)


def attach(dev):
    """Compile this module's shaders onto an existing device, once.

    Same guard and same reason as ``stacame.attach``: bind groups are cached by
    pipeline object and a second attach would invalidate them.
    """
    for name, code in SHADERS.items():
        if name in dev.pipe:
            continue
        dev.pipe[name] = dev.dev.create_compute_pipeline(
            layout="auto",
            compute={"module": dev.dev.create_shader_module(code=code),
                     "entry_point": "main"})


def _edge_index(dev, src, dst, n_gene, n_cell):
    """The two edge orders the passes need, built here rather than via Graph.

    ``Graph`` keys its buffers by fixed global names and builds its ranges for
    one ``n``; this graph has a different source and destination cardinality,
    so the arrays are built explicitly.  Cell order (destination-sorted) is
    where the per-spot softmax lives; gene order (source-sorted) is where the
    backward's gather back to the source features runs, with ``IDX`` mapping a
    gene-ordered edge to its position in the cell-ordered attention arrays.
    """
    src = np.asarray(src, np.uint32)
    dst = np.asarray(dst, np.uint32)
    pd = np.argsort(dst, kind="stable")
    src_c, dst_c = src[pd], dst[pd]
    c0 = np.searchsorted(dst_c, np.arange(n_cell), "left").astype(np.uint32)
    c1 = np.searchsorted(dst_c, np.arange(n_cell), "right").astype(np.uint32)
    ps = np.argsort(src, kind="stable")
    inv_pd = np.argsort(pd)
    idx = inv_pd[ps].astype(np.uint32)
    dstg = dst[ps]
    g0 = np.searchsorted(src[ps], np.arange(n_gene), "left").astype(np.uint32)
    g1 = np.searchsorted(src[ps], np.arange(n_gene), "right").astype(np.uint32)
    return {"SRC": dev.up(src_c), "DST": dev.up(dst_c),
            "SD": dev.up(c0), "ED": dev.up(c1),
            "IDX": dev.up(idx), "DSTG": dev.up(dstg),
            "SG": dev.up(g0), "EG": dev.up(g1)}


def _adam_step(dev, cp, b, pgrad, pshape, t, lr, wd, stat="stat"):
    """One Adam step over ``pgrad`` == [(parameter, gradient), ...].

    Same arithmetic as ``stagate_epoch.Epoch.apply``: core's ``adam`` kernel,
    torch's bias correction (``c1 = 1 - 0.9**t``), weight decay folded into
    the gradient, and the clip factor read from ``stat[2]`` on the device.
    """
    c1, c2 = 1.0 - 0.9 ** t, 1.0 - 0.999 ** t
    for pname, gname in pgrad:
        ln = int(np.prod(pshape[pname]))
        dev.dispatch(cp, "adam",
                     [pname, "m_" + pname, "v_" + pname, gname, stat],
                     U(ln, fbits(lr), fbits(wd), fbits(c1), fbits(c2)),
                     (ln + 63) // 64, scope=b)


def _edge_sets(dev, src, dst, n_src, n_dst, tag):
    """The two edge orders a relation needs, plus its inverse in-degree.

    ``SRC`` is the source of each destination-sorted edge (forward
    aggregation walks a destination's in-edges contiguously); ``DST`` is the
    destination of each source-sorted edge (the backward scatters a
    destination-row gradient back to the sources); ``SD``/``ED`` and
    ``SS``/``ES`` are the two range tables.  This is core's ``Graph`` split
    by relation, with independent source and destination cardinalities, which
    ``Graph`` cannot express.  ``INV`` is ``1/max(in-degree,1)`` -- the
    ``norm='right'`` divisor ``GraphConvLayer`` applies after aggregating
    (base_layers.py:899-907).
    """
    src = np.asarray(src, np.int64)
    dst = np.asarray(dst, np.int64)
    assert src.size == dst.size
    if src.size == 0:
        # upstream skips a relation whose graph has no edge
        # (heteroframe.py:154-155), so an empty relation is dropped, not walked
        return {}, 0
    assert src.min() >= 0 and src.max() < n_src
    assert dst.min() >= 0 and dst.max() < n_dst
    pd = np.argsort(dst, kind="stable")
    ps = np.argsort(src, kind="stable")
    dst_d = dst[pd]
    src_s = src[ps]
    rng_d = np.arange(n_dst)
    rng_s = np.arange(n_src)
    deg = np.bincount(dst, minlength=n_dst)
    inv = (1.0 / np.maximum(deg, 1)).astype(np.float32)
    return {
        f"{tag}_SRC": dev.up(src[pd].astype(np.uint32)),
        f"{tag}_DST": dev.up(dst[ps].astype(np.uint32)),
        f"{tag}_SD": dev.up(np.searchsorted(dst_d, rng_d, "left").astype(np.uint32)),
        f"{tag}_ED": dev.up(np.searchsorted(dst_d, rng_d, "right").astype(np.uint32)),
        f"{tag}_SS": dev.up(np.searchsorted(src_s, rng_s, "left").astype(np.uint32)),
        f"{tag}_ES": dev.up(np.searchsorted(src_s, rng_s, "right").astype(np.uint32)),
        f"{tag}_INV": dev.up(inv),
    }, int(src.size)


def _xavier_uniform(rng, shape, gain):
    """torch's ``xavier_uniform_``: a = gain*sqrt(6/(fan_in+fan_out))."""
    a = gain * np.sqrt(6.0 / (shape[0] + shape[1]))
    return rng.uniform(-a, a, shape).astype(np.float32)


# the relations ``HiddenRRGCN`` builds a module for (hidden.py:169-175);
# ``HeteroGraphConv.forward`` skips any other edge type of the graph
# (heteroframe.py:145-147), so a caller may pass a graph with more.
HIDDEN_RELS = ("expressed_by", "self_loop_cell", "similar_to", "express",
               "self_loop_gene")
# the short buffer tag of each relation, and the single-letter node type used
# in this module's parameter names (upstream spells them 'cell' and 'gene')
HIDDEN_TAGS = {"expressed_by": "eb", "self_loop_cell": "sc",
               "similar_to": "st", "express": "ex", "self_loop_gene": "sg"}
NTYPE = {"cell": "C", "gene": "G"}


class GATHead:
    """``BaseMixConvLayer(GAT over expressed_by)`` + LayerNorm + LS-CE.

    One ``run()`` is one encoder: forward, backward, no readback.
    ``update()`` applies one Adam step to the seven parameters, in the shape
    ``stagate_epoch.Epoch.apply`` has; it reads the clip factor from ``stat``,
    which starts at 1.0 because the trainer never clips (utils/train.py:312).

    ``xg``/``xc`` name the two input buffers the forward reads.  They default
    to this module's own ``hg``/``hc`` (the tracer's fixed embedding); a
    ``CGGC`` points them at the hidden block's last output, so the head reads
    it where it already is instead of copying it.
    """

    def __init__(self, dev: Device, n_cell, n_gene, h, heads, n_class,
                 src, dst, seed=0, eps=0.1, lr=3e-4, wd=1e-2,
                 attn_dropout=0.0):
        attach(dev)
        self.dev = dev
        self.n_cell, self.n_gene = int(n_cell), int(n_gene)
        self.H, self.NH, self.C = int(h), int(heads), int(n_class)
        self.HC = self.NH * self.C
        self.eps = float(eps)
        self.e = int(np.asarray(src).size)
        # `attn_drop=0.6` in train mode (base_layers.py, GraphAttentionLayer):
        # applied to the softmax'd coefficients, 0 is eval
        self.attn_dropout = float(attn_dropout)
        self.seed = int(seed)
        self.draws = 0
        # upstream's inference path (`infer_for_nodes`) calls
        # ``model.train(False)`` before scoring, so the scored logits are
        # eval-mode: no dropout draw and no mask. Training keeps the masks.
        self.eval_mode = False
        src = np.asarray(src, np.int64)
        dst = np.asarray(dst, np.int64)
        assert src.min() >= 0 and src.max() < self.n_gene
        assert dst.min() >= 0 and dst.max() < self.n_cell
        self.idx = _edge_index(dev, src, dst, self.n_gene, self.n_cell)
        # the longest reduction the split kernels can be handed: one gene's
        # edges (DELG/dF) and one spot's (DELD)
        self.max_g = int(np.bincount(src, minlength=self.n_gene).max())
        self.max_c = int(np.bincount(dst, minlength=self.n_cell).max())
        # set to an int to pin the split count; a check uses it to exercise the
        # stacked path on a test-sized graph
        self.force_splits = None
        nc, ng, H, NH, C, HC, e = (self.n_cell, self.n_gene, self.H, self.NH,
                                   self.C, self.HC, self.e)
        rng = np.random.RandomState(seed)
        # xavier_normal(gain=sqrt(2)), as reset_parameters does: for a weight
        # (out, in) that is gain*sqrt(2/(in+out)); for attn of shape
        # (1, heads, C) torch reads fan_in = heads*C and fan_out = C.
        wstd = np.sqrt(2.0) * np.sqrt(2.0 / (H + HC))
        astd = np.sqrt(2.0) * np.sqrt(2.0 / (HC + C))
        self.init = {
            "WS": (rng.randn(HC, H) * wstd).astype(np.float32),
            "WD": (rng.randn(HC, H) * wstd).astype(np.float32),
            "AL": (rng.randn(NH, C) * astd).astype(np.float32),
            "AR": (rng.randn(NH, C) * astd).astype(np.float32),
            "GAM": np.ones(C, np.float32),
            "BET": np.zeros(C, np.float32),
            "BS": np.zeros(C, np.float32),
        }
        b = {k: dev.up(v) for k, v in self.init.items()}
        self.pshape = {k: v.shape for k, v in self.init.items()}
        self.pgrad = [(k, "g" + k) for k in self.init]
        for k in self.init:
            b["g" + k] = dev.buf(self.init[k].shape)
            b["m_" + k] = dev.buf(self.init[k].shape)
            b["v_" + k] = dev.buf(self.init[k].shape)
        # stat[2] is the clip factor Adam scales the gradient by; upstream's
        # trainer never clips, so it starts at 1.0 and update() leaves it there.
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        b.update(self.idx)
        b.update({
            "hg": dev.buf((ng, H)), "hc": dev.buf((nc, H)),
            "FG": dev.buf((ng, HC)), "FC": dev.buf((nc, HC)),
            "EL": dev.buf((ng, NH)), "ER": dev.buf((nc, NH)),
            "S": dev.buf((e, NH)), "MX": dev.buf((nc, NH)),
            "EX": dev.buf((e, NH)), "DEN": dev.buf((nc, NH)),
            "AT": dev.buf((e, NH)),
            # the attention after dropout (aliases AT when it is off)
            "ATm": dev.buf((e, NH)), "ATM": dev.buf((e, NH)),
            "DATTm": dev.buf((e, NH)),
            "O": dev.buf((nc, C)), "XH": dev.buf((nc, C)),
            "Z": dev.buf((nc, C)), "Y": dev.buf((nc, C)),
            "RSTD": dev.buf(nc),
            "DLOG": dev.buf((nc, C)), "ROWL": dev.buf(nc),
            "LOSS": dev.buf(1), "DLBL": dev.buf((nc, C)),
            "GTMP": dev.buf((nc, C)),
            "DO": dev.buf((nc, C)), "DATT": dev.buf((e, NH)),
            "DSD": dev.buf((nc, NH)), "DU": dev.buf((e, NH)),
            "DELG": dev.buf((ng, NH)), "DELD": dev.buf((nc, NH)),
            "DFG": dev.buf((ng, HC)), "DFC": dev.buf((nc, HC)),
            "DHG": dev.buf((ng, H)), "DHC": dev.buf((nc, H)),
            "YLAB": dev.buf(nc, np.uint32), "WT": dev.buf(C),
            # 1 for the rows in the loss, 0 for the rest; all ones until a
            # minibatch step narrows it (see set_rows)
            "MSK": dev.up(np.ones(nc, np.float32)),
        })
        self.b = b
        self.wsum = 0.0
        # per-row loss weights and the batch's two normalisers; set_labels and
        # set_rows keep them in step with the device mask
        self._y = np.zeros(nc, np.uint32)
        self._w = np.zeros(C, np.float32)
        self._rows = nc
        self._wsum = 0.0
        self.lr, self.wd, self.t = float(lr), float(wd), 0
        self.xg, self.xc = "hg", "hc"

    def _dm_seed(self):
        """This step's attention-mask seed; see ``HiddenBlock._dm_seed``."""
        return ((0x9E3779B1 * self.draws + 0x27D4EB2F + self.seed)
                & 0xFFFFFFFF)

    # ---- inputs --------------------------------------------------------
    def set_labels(self, labels, weights):
        """The loss's two inputs, for a caller that supplies its own embedding
        (``CGGC`` points ``xg``/``xc`` at the hidden block's output)."""
        dev, b = self.dev, self.b
        q = dev.queue
        y = np.asarray(labels, np.uint32).reshape(-1)
        w = np.asarray(weights, np.float32).reshape(-1)
        assert y.shape == (self.n_cell,), y.shape
        assert w.shape == (self.C,), w.shape
        q.write_buffer(b["YLAB"], 0, y.tobytes())
        q.write_buffer(b["WT"], 0, w.tobytes())
        # the batch's own weight sum, the NLL term's normaliser; a full-batch
        # step has every row in the mask
        self.wsum = float(w[y].sum())
        assert self.wsum > 0.0, "the class weights give every label zero mass"
        self._y, self._w = y, w
        self._rows, self._wsum = int(self.n_cell), self.wsum
        q.write_buffer(b["MSK"], 0,
                       np.ones(self.n_cell, np.float32).tobytes())

    def set_rows(self, rows):
        """Restrict the loss to ``rows`` (cell indices); ``None`` restores all.

        DGL's neighbour sampler hands every step a batch of reference cells.
        The rows outside it contribute nothing to the loss or its gradient,
        and both normalisers -- the row count and the class-weight sum -- are
        taken over the batch, which is what upstream's per-batch
        cross-entropy does. ``set_labels`` must have run: the weight sum is
        read from the labels and class weights.
        """
        if rows is None:
            mask = np.ones(self.n_cell, np.float32)
        else:
            mask = np.zeros(self.n_cell, np.float32)
            mask[np.asarray(rows, np.int64)] = 1.0
        rows_n = int(mask.sum())
        if rows_n == 0:
            raise ValueError("set_rows was handed an empty batch")
        wsum = float((self._w[self._y] * mask).sum())
        if wsum <= 0.0:
            raise ValueError("the batch's class weights sum to zero")
        self.dev.queue.write_buffer(self.b["MSK"], 0, mask.tobytes())
        self._rows, self._wsum = rows_n, wsum

    def set_inputs(self, h_gene, h_cell, labels, weights):
        dev, b = self.dev, self.b
        q = dev.queue
        for name, arr in (("hg", h_gene), ("hc", h_cell)):
            q.write_buffer(b[name], 0,
                           np.ascontiguousarray(arr, np.float32).tobytes())
        self.set_labels(labels, weights)

    def _splits(self, n_items, cap=64, target=64):
        """How many ways to cut a reduction axis of ``n_items``.

        ``target`` is the least work a thread is worth waking for; below it the
        partials and the stacking pass cost more than the serial chain saved.
        """
        if self.force_splits:
            return int(self.force_splits)
        return max(1, min(cap, int(n_items) // target))

    # ---- one step ------------------------------------------------------
    def run(self, stop="backward"):
        dev, b = self.dev, self.b
        ng, nc, e = self.n_gene, self.n_cell, self.e
        H, NH, C, HC = self.H, self.NH, self.C, self.HC
        gh = fbits(1.0 / NH)
        ge = fbits(self.eps)
        if not self.eval_mode:
            self.draws += 1
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)

        # forward: embeddings, per-head scores and the per-spot softmax
        dev.gemm(cp, self.xg, "WS", "FG", ng, HC, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.gemm(cp, self.xc, "WD", "FC", nc, HC, H, A=(H, 1), B=(1, H),
                 scope=b)
        dev.dispatch(cp, "sm_dot", ["FG", "AL", "EL"], U(ng, NH, C, gh),
                     dev.grid(ng * NH)[0], scope=b)
        dev.dispatch(cp, "sm_dot", ["FC", "AR", "ER"], U(nc, NH, C, gh),
                     dev.grid(nc * NH)[0], scope=b)
        dev.dispatch(cp, "sm_score", ["EL", "ER", "SRC", "DST", "S"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_mx", ["S", "SD", "ED", "MX"],
                     U(nc, NH, dev.grid(nc * NH)[1]), dev.grid(nc * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_ex", ["S", "MX", "DST", "EX"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_den", ["EX", "SD", "ED", "DEN"],
                     U(nc, NH, dev.grid(nc * NH)[1]), dev.grid(nc * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_att", ["EX", "DEN", "DST", "AT"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        # attn_drop: applied to the softmax'd coefficients, as upstream's
        # GraphAttentionLayer does before the message pass
        att = "AT"
        if self.attn_dropout > 0.0 and not self.eval_mode:
            gr, st = dev.grid(e * NH)
            dev.dispatch(cp, "sm_dm", ["ATM"],
                         U(e * NH, self._dm_seed(), st,
                           fbits(1.0 - self.attn_dropout)), gr, scope=b)
            dev.dispatch(cp, "mul", ["AT", "ATM", "ATm"], U(e * NH, st), gr,
                         scope=b)
            att = "ATm"
        dev.dispatch(cp, "sm_msg", [att, "FG", "SRC", "SD", "ED", "O"],
                     U(nc, NH, C, gh, dev.grid(nc * C)[1]),
                     dev.grid(nc * C)[0], scope=b)
        if stop == "msg":
            cp.end()
            dev.submit(enc)
            return
        _ln(dev, cp, ["O", "GAM", "BET", "BS", "XH", "Z", "Y", "RSTD"],
            nc, C, 1e-5, b)
        dev.dispatch(cp, "sm_lsce", ["Y", "YLAB", "WT", "DLOG", "ROWL", "MSK"],
                     U(nc, C, ge, fbits(self._wsum), dev.grid(nc)[1],
                       fbits(float(self._rows))),
                     dev.grid(nc)[0], scope=b)
        dev.dispatch(cp, "sumv", ["ROWL", "LOSS"], U(nc), 1, scope=b)
        if stop in ("forward", "logits"):
            cp.end()
            dev.submit(enc)
            return

        # backward: loss -> LN -> head mean -> edge softmax -> el/er -> fc
        dev.dispatch(cp, "colsum", ["DLOG", "gBS"], U(nc, C), C, scope=b)
        _lnb(dev, cp, ["DLOG", "XH", "RSTD", "GAM", "DO"], nc, C, b)
        # dgamma/dbeta: column sums of dy*xhat and dy
        dev.dispatch(cp, "mul", ["DLOG", "XH", "GTMP"],
                     U(nc * C, dev.grid(nc * C)[1]), dev.grid(nc * C)[0],
                     scope=b)
        dev.dispatch(cp, "colsum", ["GTMP", "gGAM"], U(nc, C), C, scope=b)
        dev.dispatch(cp, "colsum", ["DLOG", "gBET"], U(nc, C), C, scope=b)
        dev.dispatch(cp, "sm_datt", ["DO", "FG", "SRC", "DST", "DATT"],
                     U(e, NH, C, gh, dev.grid(e * NH)[1]),
                     dev.grid(e * NH)[0], scope=b)
        datt = "DATT"
        if self.attn_dropout > 0.0:
            gr, st = dev.grid(e * NH)
            dev.dispatch(cp, "mul", ["DATT", "ATM", "DATTm"],
                         U(e * NH, st), gr, scope=b)
            datt = "DATTm"
        # the incoming gradient is masked (dropout's backward), but the
        # softmax Jacobian is taken at the *pre-dropout* coefficients:
        # dropout sits after the softmax, so its output is not the softmax
        # probability the Jacobian needs. Passing the masked ``att`` here
        # corrupts the gradient at attn_drop=0.6 (measured: 0.52 accuracy).
        dev.dispatch(cp, "sm_sumd", [datt, "AT", "SD", "ED", "DSD"],
                     U(nc, NH, dev.grid(nc * NH)[1]), dev.grid(nc * NH)[0],
                     scope=b)
        dev.dispatch(cp, "sm_du", [datt, "DSD", "DEN", "EX", "S", "DST",
                                   "DU"],
                     U(e, NH, dev.grid(e * NH)[1]), dev.grid(e * NH)[0],
                     scope=b)
        # the three long reductions: each is split over its own axis and stacked
        s_de = self._splits(self.max_g)
        ndg = ng * NH
        part = _split_part(dev, "DELG", ndg, s_de)
        dev.dispatch(cp, "sm_des", ["DU", "IDX", "SG", "EG", part],
                     U(ng, NH, s_de, 1), ((ndg + 63) // 64 * s_de,), scope=b)
        _split_reduce(dev, cp, part, "DELG", ndg, s_de, b)
        s_dld = self._splits(self.max_c)
        ndd = nc * NH
        part = _split_part(dev, "DELD", ndd, s_dld)
        dev.dispatch(cp, "sm_des", ["DU", "IDX", "SD", "ED", part],
                     U(nc, NH, s_dld, 0), ((ndd + 63) // 64 * s_dld,), scope=b)
        _split_reduce(dev, cp, part, "DELD", ndd, s_dld, b)
        s_dxf = self._splits(self.max_g)
        ndf = ng * HC
        part = _split_part(dev, "DFG", ndf, s_dxf)
        dev.dispatch(cp, "sm_dxfs", [att, "DO", "IDX", "DSTG", "SG", "EG",
                                     part],
                     U(ng, NH, C, s_dxf, gh), ((ndf + 63) // 64 * s_dxf,),
                     scope=b)
        _split_reduce(dev, cp, part, "DFG", ndf, s_dxf, b)
        dev.dispatch(cp, "sm_dotb", ["DELG", "AL", "DFG"],
                     U(ng, NH, C, dev.grid(ng * HC)[1], 0),
                     dev.grid(ng * HC)[0], scope=b)
        dev.dispatch(cp, "sm_dotb", ["DELD", "AR", "DFC"],
                     U(nc, NH, C, dev.grid(nc * HC)[1], 1),
                     dev.grid(nc * HC)[0], scope=b)
        # dA: the node axis is 32,340 long on the cell side -- split, then stack
        for de, f, out, nodes in (("DELG", "FG", "gAL", ng),
                                  ("DELD", "FC", "gAR", nc)):
            s_dab = self._splits(nodes, cap=128, target=256)
            part = _split_part(dev, out, HC, s_dab)
            dev.dispatch(cp, "sm_dabs", [de, f, part], U(NH, C, nodes, s_dab),
                         ((HC + 63) // 64 * s_dab,), scope=b)
            _split_reduce(dev, cp, part, out, HC, s_dab, b)
        dev.dw_gemm(cp, "DFG", self.xg, "gWS", HC, H, ng, scope=b)
        dev.dw_gemm(cp, "DFC", self.xc, "gWD", HC, H, nc, scope=b)
        dev.gemm(cp, "DFG", "WS", "DHG", ng, H, HC, A=(HC, 1), B=(H, 1),
                 scope=b)
        dev.gemm(cp, "DFC", "WD", "DHC", nc, H, HC, A=(HC, 1), B=(H, 1),
                 scope=b)
        cp.end()
        dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def logits(self):
        return self.dev.read("Y", (self.n_cell, self.C), self.b)

    def loss(self):
        return float(self.dev.read("LOSS", (1,), self.b)[0])

    def tensors(self):
        """Every intermediate the check compares, in one readback."""
        nc, ng, e, NH, C, HC = (self.n_cell, self.n_gene, self.e, self.NH,
                                self.C, self.HC)
        get = lambda n, s: self.dev.read(n, s, self.b)          # noqa: E731
        return {
            "FG": get("FG", (ng, HC)), "FC": get("FC", (nc, HC)),
            "EL": get("EL", (ng, NH)), "ER": get("ER", (nc, NH)),
            "S": get("S", (e, NH)), "EX": get("EX", (e, NH)),
            "AT": get("AT", (e, NH)), "O": get("O", (nc, C)),
            "Z": get("Z", (nc, C)), "Y": get("Y", (nc, C)),
            "DLOG": get("DLOG", (nc, C)), "DO": get("DO", (nc, C)),
            "DATT": get("DATT", (e, NH)), "DU": get("DU", (e, NH)),
            "DELG": get("DELG", (ng, NH)), "DELD": get("DELD", (nc, NH)),
        }

    def grads(self):
        nc, ng, H, NH, C, HC = (self.n_cell, self.n_gene, self.H, self.NH,
                                self.C, self.HC)
        get = lambda n, s: self.dev.read(n, s, self.b)          # noqa: E731
        return {"WS": get("gWS", (HC, H)), "WD": get("gWD", (HC, H)),
                "AL": get("gAL", (NH, C)), "AR": get("gAR", (NH, C)),
                "GAM": get("gGAM", (C,)), "BET": get("gBET", (C,)),
                "BS": get("gBS", (C,)),
                "hg": get("DHG", (ng, H)), "hc": get("DHC", (nc, H))}

    def params(self):
        return {k: self.dev.read(k, v.shape, self.b)
                for k, v in self.init.items()}

    # ---- optimiser -----------------------------------------------------
    def apply(self, stat="stat"):
        """One Adam step over the seven parameters, signed like
        ``stagate_epoch.Epoch.apply``: ``self.t`` gives the bias correction,
        ``stat[2]`` scales the gradient, and the weight decay is folded into
        it inside core's kernel the way torch does it."""
        self.t += 1
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        _adam_step(self.dev, cp, self.b, self.pgrad, self.pshape,
                   self.t, self.lr, self.wd, stat)
        cp.end()
        self.dev.submit(enc)

    update = apply


class EmbedLayer:
    """``GeneralRGCLayer`` over ``express`` and ``self_loop_cell``.

    From ``CGGCNet._build_embed_layer`` (cggc.py:306-324) and
    ``GeneralRGCLayer`` (base_layers.py:413-591), at the parameters of
    PARAMETERS.py:29-54: ``norm='right'``, a ``(n_feats, h_dim)`` weight per
    relation ``xavier_uniform_(gain=sqrt(2))`` (the 'relu' gain), bias on both
    node types, ``activation=LeakyReLU(0.05)``, and a LayerNorm on both node
    types because ``layernorm_ntypes`` is set to ``g.ntypes``.

    ``GraphConvLayer`` (base_layers.py:760-915) aggregates the source rows
    over in-edges, multiplies by the relation weight and divides by the
    destination's in-degree (clamped to 1).  Upstream multiplies *before*
    aggregating when ``in_dim > out_dim`` (base_layers.py:881-897) and after
    otherwise; the two are the same function because aggregation is linear,
    so this port keeps one order (``self.pre``) chosen the way upstream
    chooses it, and the check runs both.

    ``express`` is ``(src cell, dst gene)``, ``self_loop`` is
    ``(src cell, dst cell)`` -- upstream a sparse identity.  The two relations
    write to different destination types, so ``HeteroGraphConv``'s sum has
    nothing to add up here; it matters in ``HiddenBlock``.
    """

    def __init__(self, dev, n_cell, n_gene, n_feat, H, express, self_loop,
                 seed=0, slope=0.05, lr=3e-4, wd=1e-2, dropout=0.0):
        attach(dev)
        self.dev = dev
        self.Nc, self.Ng = int(n_cell), int(n_gene)
        self.F, self.H = int(n_feat), int(H)
        self.slope = float(slope)
        # CGGCNet passes the model's ``dropout`` down to this layer too
        # (cggc.py:148-150 overrides _build_embed_layer's own default of 0),
        # and GeneralRGCLayer's ``_apply`` ends on it (base_layers.py:454).
        # ``dropout_feat``, the one on the input features, stays 0.
        self.dropout = float(dropout)
        self.seed = int(seed)
        self.draws = 0
        # eval-mode forward (upstream's ``model.train(False)`` at inference):
        # no mask draw, dropout is the identity
        self.eval_mode = False
        self.lr, self.wd, self.t = float(lr), float(wd), 0
        # GraphConvLayer's two arithmetic paths (base_layers.py:881-897)
        self.pre = self.F > self.H
        rng = np.random.RandomState(seed)
        gain = np.sqrt(2.0)                    # calculate_gain('relu')
        self.init = {
            "e_WX": _xavier_uniform(rng, (self.F, self.H), gain),
            "e_WSELF": _xavier_uniform(rng, (self.F, self.H), gain),
            "e_bG": np.zeros(self.H, np.float32),
            "e_bC": np.zeros(self.H, np.float32),
            "e_gamG": np.ones(self.H, np.float32),
            "e_betG": np.zeros(self.H, np.float32),
            "e_gamC": np.ones(self.H, np.float32),
            "e_betC": np.zeros(self.H, np.float32),
        }
        self.pshape = {k: v.shape for k, v in self.init.items()}
        self.pgrad = [(k, "g" + k) for k in self.init]
        Nc, Ng, F, H = self.Nc, self.Ng, self.F, self.H
        b = {k: dev.up(v) for k, v in self.init.items()}
        b["e_X"] = dev.buf((Nc, F))
        for k in self.init:
            b["g" + k] = dev.buf(self.init[k].shape)
            b["m_" + k] = dev.buf(self.init[k].shape)
            b["v_" + k] = dev.buf(self.init[k].shape)
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        ex, e_ex = _edge_sets(dev, express[0], express[1], Nc, Ng, "e_ex")
        sc, e_sc = _edge_sets(dev, self_loop[0], self_loop[1], Nc, Nc, "e_sc")
        assert e_ex > 0, "the express relation has no edge"
        assert e_sc > 0, "the self_loop_cell relation has no edge"
        b.update(ex)
        b.update(sc)
        if self.pre:
            b["e_fm_ex"] = dev.buf((Nc, H))
            b["e_fm_sc"] = dev.buf((Nc, H))
            b["e_agg_ex"] = dev.buf((Ng, H))
            b["e_agg_sc"] = dev.buf((Nc, H))
            # the weight was already applied, so the "after relation weight"
            # tensor is the aggregation itself
            b["e_aw_ex"] = b["e_agg_ex"]
            b["e_aw_sc"] = b["e_agg_sc"]
            b["e_dfm_ex"] = dev.buf((Nc, H))
            b["e_dfm_sc"] = dev.buf((Nc, H))
        else:
            b["e_agg_ex"] = dev.buf((Ng, F))
            b["e_agg_sc"] = dev.buf((Nc, F))
            b["e_aw_ex"] = dev.buf((Ng, H))
            b["e_aw_sc"] = dev.buf((Nc, H))
            b["e_dagg_ex"] = dev.buf((Ng, F))
            b["e_dagg_sc"] = dev.buf((Nc, F))
        for t, n in (("g", Ng), ("c", Nc)):
            for nm in ("y", "xh", "z", "pre", "dp", "dy", "tmp"):
                b[f"e_{nm}_{t}"] = dev.buf((n, H))
            b[f"e_rstd_{t}"] = dev.buf(n)
            if self.dropout > 0.0:
                b[f"e_dm_{t}"] = dev.buf((n, H))
        # The two outputs the next layer reads, named by node type: the hidden
        # block addresses its input by ("cell", "gene"), not by this module's
        # short "c"/"g" tags.
        b["e_out_gene"] = dev.buf((Ng, H))
        b["e_out_cell"] = dev.buf((Nc, H))
        b["e_daw_ex"] = dev.buf((Ng, H))
        b["e_daw_sc"] = dev.buf((Nc, H))
        b["e_dx"] = dev.buf((Nc, F))
        self.b = b
        dev.register(self.b)

    def _dm_seed(self, ntype):
        """The mask seed for one node type and draw; see
        ``HiddenBlock._dm_seed``."""
        gene = 1 if ntype == "g" else 0
        return ((0x9E3779B1 * self.draws + 0x85EBCA6B * (gene + 1)
                 + self.seed) & 0xFFFFFFFF)

    # ---- inputs --------------------------------------------------------
    def set_input(self, X):
        assert np.shape(X) == (self.Nc, self.F), np.shape(X)
        self.dev.queue.write_buffer(
            self.b["e_X"], 0, np.ascontiguousarray(X, np.float32).tobytes())

    # ---- forward -------------------------------------------------------
    def forward(self):
        dev, b = self.dev, self.b
        Nc, Ng, F, H = self.Nc, self.Ng, self.F, self.H
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        if self.pre:
            dev.gemm(cp, "e_X", "e_WX", "e_fm_ex", Nc, H, F, A=(F, 1),
                     B=(H, 1), scope=b)
            _rsum(dev, cp, ["e_ex_SRC", "e_ex_SD", "e_ex_ED", "e_fm_ex",
                            "e_agg_ex"], Ng, H, 0, b)
            dev.gemm(cp, "e_X", "e_WSELF", "e_fm_sc", Nc, H, F, A=(F, 1),
                     B=(H, 1), scope=b)
            _rsum(dev, cp, ["e_sc_SRC", "e_sc_SD", "e_sc_ED", "e_fm_sc",
                            "e_agg_sc"], Nc, H, 0, b)
        else:
            _rsum(dev, cp, ["e_ex_SRC", "e_ex_SD", "e_ex_ED", "e_X",
                            "e_agg_ex"], Ng, F, 0, b)
            dev.gemm(cp, "e_agg_ex", "e_WX", "e_aw_ex", Ng, H, F, A=(F, 1),
                     B=(H, 1), scope=b)
            _rsum(dev, cp, ["e_sc_SRC", "e_sc_SD", "e_sc_ED", "e_X",
                            "e_agg_sc"], Nc, F, 0, b)
            dev.gemm(cp, "e_agg_sc", "e_WSELF", "e_aw_sc", Nc, H, F,
                     A=(F, 1), B=(H, 1), scope=b)
        gr, st = dev.grid(Ng * H)
        dev.dispatch(cp, "sm_axpyr", ["e_aw_ex", "e_ex_INV", "e_y_g"],
                     U(Ng * H, H, st, 0), gr, scope=b)
        gr, st = dev.grid(Nc * H)
        dev.dispatch(cp, "sm_axpyr", ["e_aw_sc", "e_sc_INV", "e_y_c"],
                     U(Nc * H, H, st, 0), gr, scope=b)
        slope = fbits(self.slope)
        if not self.eval_mode:
            self.draws += 1
        for n, t, gam, bet, bias in ((Ng, "g", "e_gamG", "e_betG", "e_bG"),
                                     (Nc, "c", "e_gamC", "e_betC", "e_bC")):
            _ln(dev, cp, [f"e_y_{t}", gam, bet, bias, f"e_xh_{t}",
                           f"e_z_{t}", f"e_pre_{t}", f"e_rstd_{t}"],
                    n, H, 1e-5, b)
            gr, st = dev.grid(n * H)
            out = "e_out_gene" if t == "g" else "e_out_cell"
            if self.dropout == 0.0 or self.eval_mode:
                dev.dispatch(cp, "sm_lky", [f"e_pre_{t}", out],
                             U(n * H, slope, st), gr, scope=b)
            else:
                dev.dispatch(cp, "sm_lky", [f"e_pre_{t}", f"e_tmp_{t}"],
                             U(n * H, slope, st), gr, scope=b)
                dev.dispatch(cp, "sm_dm", [f"e_dm_{t}"],
                             U(n * H, self._dm_seed(t), st,
                               fbits(1.0 - self.dropout)), gr, scope=b)
                dev.dispatch(cp, "mul", [f"e_tmp_{t}", f"e_dm_{t}", out],
                             U(n * H, st), gr, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- backward ------------------------------------------------------
    def backward(self, dout_gene, dout_cell):
        dev, b = self.dev, self.b
        Nc, Ng, F, H = self.Nc, self.Ng, self.F, self.H
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        slope = fbits(self.slope)
        for n, t, out, gam, bias in ((Ng, "g", dout_gene, "e_gamG", "e_bG"),
                                     (Nc, "c", dout_cell, "e_gamC", "e_bC")):
            gr, st = dev.grid(n * H)
            din = out
            if self.dropout > 0.0:
                # the forward's own mask, ahead of the activation's derivative
                dev.dispatch(cp, "mul", [out, f"e_dm_{t}", f"e_tmp_{t}"],
                             U(n * H, st), gr, scope=b)
                din = f"e_tmp_{t}"
            dev.dispatch(cp, "sm_lkyb", [f"e_pre_{t}", din, f"e_dp_{t}"],
                         U(n * H, slope, st), gr, scope=b)
            dev.dispatch(cp, "sm_csum", [f"e_dp_{t}", "g" + bias],
                         U(n, H, 0), H, scope=b)
            dev.dispatch(cp, "mul", [f"e_dp_{t}", f"e_xh_{t}", f"e_tmp_{t}"],
                         U(n * H, st), gr, scope=b)
            dev.dispatch(cp, "sm_csum", [f"e_tmp_{t}", "g" + gam],
                         U(n, H, 0), H, scope=b)
            dev.dispatch(cp, "sm_csum", [f"e_dp_{t}", "g" + gam.replace("gam", "bet")],
                         U(n, H, 0), H, scope=b)
            _lnb(dev, cp, [f"e_dp_{t}", f"e_xh_{t}", f"e_rstd_{t}", gam,
                            f"e_dy_{t}"], n, H, b)
        # express: d(aggregate) = dY / in-degree, then dW and dX
        gr, st = dev.grid(Ng * H)
        dev.dispatch(cp, "sm_axpyr", ["e_dy_g", "e_ex_INV", "e_daw_ex"],
                     U(Ng * H, H, st, 0), gr, scope=b)
        if self.pre:
            _rsum(dev, cp, ["e_ex_DST", "e_ex_SS", "e_ex_ES", "e_daw_ex",
                            "e_dfm_ex"], Nc, H, 0, b)
            dev.dw_gemm(cp, "e_X", "e_dfm_ex", "g" + "e_WX", F, H, Nc, scope=b)
            dev.gemm(cp, "e_dfm_ex", "e_WX", "e_dx", Nc, F, H, A=(H, 1),
                     B=(1, H), acc=0, scope=b)
        else:
            dev.dw_gemm(cp, "e_agg_ex", "e_daw_ex", "ge_WX", F, H, Ng, scope=b)
            dev.gemm(cp, "e_daw_ex", "e_WX", "e_dagg_ex", Ng, F, H, A=(H, 1),
                     B=(1, H), scope=b)
            _rsum(dev, cp, ["e_ex_DST", "e_ex_SS", "e_ex_ES", "e_dagg_ex",
                            "e_dx"], Nc, F, 0, b)
        # self_loop_cell: the same, accumulating into dX
        gr, st = dev.grid(Nc * H)
        dev.dispatch(cp, "sm_axpyr", ["e_dy_c", "e_sc_INV", "e_daw_sc"],
                     U(Nc * H, H, st, 0), gr, scope=b)
        if self.pre:
            _rsum(dev, cp, ["e_sc_DST", "e_sc_SS", "e_sc_ES", "e_daw_sc",
                            "e_dfm_sc"], Nc, H, 0, b)
            dev.dw_gemm(cp, "e_X", "e_dfm_sc", "ge_WSELF", F, H, Nc, scope=b)
            dev.gemm(cp, "e_dfm_sc", "e_WSELF", "e_dx", Nc, F, H, A=(H, 1),
                     B=(1, H), acc=1, scope=b)
        else:
            dev.dw_gemm(cp, "e_agg_sc", "e_daw_sc", "ge_WSELF", F, H, Nc,
                        scope=b)
            dev.gemm(cp, "e_daw_sc", "e_WSELF", "e_dagg_sc", Nc, F, H,
                     A=(H, 1), B=(1, H), scope=b)
            _rsum(dev, cp, ["e_sc_DST", "e_sc_SS", "e_sc_ES", "e_dagg_sc",
                            "e_dx"], Nc, F, 1, b)
        cp.end()
        dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def tensors(self):
        Nc, Ng, H = self.Nc, self.Ng, self.H
        get = lambda n, s: self.dev.read(n, s, self.b)          # noqa: E731
        out = {"agg_ex": get("e_agg_ex", (Ng, H if self.pre else self.F)),
               "aw_ex": get("e_aw_ex", (Ng, H)),
               "agg_sc": get("e_agg_sc", (Nc, H if self.pre else self.F)),
               "aw_sc": get("e_aw_sc", (Nc, H))}
        for t, n in (("g", Ng), ("c", Nc)):
            for nm in ("y", "xh", "pre", "dp", "dy"):
                out[f"{nm}_{t}"] = get(f"e_{nm}_{t}", (n, H))
            out[f"out_{t}"] = get(
                "e_out_gene" if t == "g" else "e_out_cell", (n, H))
            out[f"rstd_{t}"] = get(f"e_rstd_{t}", (n,))
        return out

    def grads(self):
        get = lambda n, s: self.dev.read(n, s, self.b)          # noqa: E731
        out = {k: get("g" + k, self.pshape[k]) for k in self.init}
        out["dx"] = get("e_dx", (self.Nc, self.F))
        return out

    def params(self):
        return {k: self.dev.read(k, v.shape, self.b)
                for k, v in self.init.items()}

    def apply(self, stat="stat"):
        self.t += 1
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        _adam_step(self.dev, cp, self.b, self.pgrad, self.pshape,
                   self.t, self.lr, self.wd, stat)
        cp.end()
        self.dev.submit(enc)

    update = apply


class HiddenBlock:
    """``HiddenRRGCN``'s shared ``BaseMixConvLayer`` (hidden.py:191-267), one
    ``GraphConvLayer`` per relation, applied ``apps`` times with one set of
    weights.

    ``PARAMETERS.py:40-41`` selects ``share_hidden_weights=True`` with
    ``num_hidden_layers=2``, so ``HiddenRGCN`` is not the branch a trained run
    takes: the same module runs twice (hidden.py:253-262).  Every relation is
    a ``GraphConvLayer(in_dim=out_dim=h_dim, norm='right', weight=True,
    bias=False, activation=None)`` (hidden.py:163-175), so the aggregate is
    summed first and multiplied afterwards, and ``HeteroGraphConv`` sums the
    relations that land on the same node type (heteroframe.py:179-183).  Then
    ``apply_out``: LayerNorm on each node type, bias, LeakyReLU(0.05)
    (base_layers.py:165-174).  ``share_layernorm=True`` leaves
    ``self.layernorms`` None (hidden.py:200-204), which is why no second
    LayerNorm sits between the two applications.

    ``rels`` maps a relation name to ``(src type, dst type, src, dst)``.  Only
    the five names ``HiddenRRGCN`` builds modules for are used; any other edge
    type is skipped the way ``HeteroGraphConv`` skips it (heteroframe.py:145).
    """

    def __init__(self, dev, n_cell, n_gene, H, rels, apps=2, seed=0,
                 slope=0.05, lr=3e-4, wd=1e-2, dropout=0.0):
        attach(dev)
        self.dev = dev
        self.Nc, self.Ng, self.H = int(n_cell), int(n_gene), int(H)
        self.apps = int(apps)
        self.slope = float(slope)
        # `dropout=0.2` per application in train mode (hidden.py:191-198 is
        # commented out upstream, so this is BaseMixConvLayer.apply_out's), 0
        # is eval and is what the float64 reference is written against.
        self.dropout = float(dropout)
        self.seed = int(seed)
        # one mask draw per forward; the Adam clock (``t``) is not the same
        # thing and must not move when a caller runs a forward without update
        self.draws = 0
        # eval-mode forward (upstream's ``model.train(False)`` at inference):
        # no mask draw, dropout is the identity
        self.eval_mode = False
        self.lr, self.wd, self.t = float(lr), float(wd), 0
        self.n = {"cell": self.Nc, "gene": self.Ng}
        self.rel = []          # (name, tag, src type, dst type)
        b = {}
        for name in HIDDEN_RELS:
            if name not in rels:
                continue
            st, dt, src, dst = rels[name]
            tag = HIDDEN_TAGS[name]
            sets, e = _edge_sets(dev, src, dst, self.n[st], self.n[dt],
                                 "h_" + tag)
            if e == 0:
                continue
            b.update(sets)
            self.rel.append((name, tag, st, dt))
        assert self.rel, "no relation of HiddenRRGCN's five has an edge"
        rng = np.random.RandomState(seed)
        self.init = {}
        for _, tag, _, _ in self.rel:
            # GraphConvLayer.reset_parameters: xavier_uniform_ with gain 1.0
            self.init["h_W_" + tag] = _xavier_uniform(
                rng, (self.H, self.H), 1.0)
        for t in ("C", "G"):
            self.init["h_b" + t] = np.zeros(self.H, np.float32)
            self.init["h_gam" + t] = np.ones(self.H, np.float32)
            self.init["h_bet" + t] = np.zeros(self.H, np.float32)
        self.pshape = {k: v.shape for k, v in self.init.items()}
        self.pgrad = [(k, "g" + k) for k in self.init]
        for k, v in self.init.items():
            b[k] = dev.up(v)
            b["g" + k] = dev.buf(v.shape)
            b["m_" + k] = dev.buf(v.shape)
            b["v_" + k] = dev.buf(v.shape)
        b["stat"] = dev.up(np.array([0.0, 0.0, 1.0], np.float32))
        for a in range(self.apps):
            for _, tag, _, dt in self.rel:
                b[f"h{a}_agg_{tag}"] = dev.buf((self.n[dt], self.H))
                b[f"h{a}_aw_{tag}"] = dev.buf((self.n[dt], self.H))
                b[f"h{a}_daw_{tag}"] = dev.buf((self.n[dt], self.H))
                b[f"h{a}_dagg_{tag}"] = dev.buf((self.n[dt], self.H))
            for t, n in self.n.items():
                for nm in ("y", "xh", "z", "pre", "out", "dp", "dy"):
                    b[f"h{a}_{nm}_{t}"] = dev.buf((n, self.H))
                b[f"h{a}_din_{t}"] = dev.buf((n, self.H))
                b[f"h{a}_rstd_{t}"] = dev.buf(n)
                if self.dropout > 0.0:
                    # the mask this application draws for this node type
                    b[f"h{a}_dm_{t}"] = dev.buf((n, self.H))
        for t, n in self.n.items():
            b[f"h_tmp_{t}"] = dev.buf((n, self.H))
        self.b = b
        # app 0 reads the embedding, every later app reads the previous output
        last = self.apps - 1
        self.out_cell = f"h{last}_out_cell"
        self.out_gene = f"h{last}_out_gene"
        self.din_cell = "h0_din_cell"
        self.din_gene = "h0_din_gene"
        dev.register(self.b)

    def _dm_seed(self, app, ntype):
        """The mask seed for one application, node type and draw.

        ``draws`` counts forwards, not optimiser steps: consecutive forwards
        get different masks whether or not they update, and a rerun of the
        same script replays the same sequence. The mixers are the usual
        32-bit odd constants; the point is that the three axes do not collide.
        """
        cell = 0 if ntype == "cell" else 1
        return ((0x9E3779B1 * self.draws + 0x85EBCA6B * (app + 1)
                 + 0xC2B2AE35 * (cell + 1) + self.seed) & 0xFFFFFFFF)

    # ---- forward -------------------------------------------------------
    def forward(self):
        dev, b = self.dev, self.b
        H = self.H
        if not self.eval_mode:
            self.draws += 1
        enc = dev.create_command_encoder()
        for a in range(self.apps):
            for t in self.n:
                enc.clear_buffer(b[f"h{a}_y_{t}"], 0, self.n[t] * H * 4)
        cp = dev.pass_(enc)
        for a in range(self.apps):
            src = {t: (f"e_out_{t}" if a == 0
                       else f"h{a - 1}_out_{t}") for t in self.n}
            for _, tag, st, dt in self.rel:
                n_dt = self.n[dt]
                gr, stride = dev.grid(n_dt * H)
                _rsum(dev, cp, [f"h_{tag}_SRC", f"h_{tag}_SD", f"h_{tag}_ED",
                                src[st], f"h{a}_agg_{tag}"], n_dt, H, 0, b)
                dev.gemm(cp, f"h{a}_agg_{tag}", "h_W_" + tag,
                         f"h{a}_aw_{tag}", n_dt, H, H, A=(H, 1), B=(H, 1),
                         scope=b)
                dev.dispatch(cp, "sm_axpyr",
                             [f"h{a}_aw_{tag}", f"h_{tag}_INV",
                              f"h{a}_y_{dt}"],
                             U(n_dt * H, H, stride, 1), gr, scope=b)
            for t, n in self.n.items():
                gr, stride = dev.grid(n * H)
                _ln(dev, cp, [f"h{a}_y_{t}", "h_gam" + NTYPE[t],
                                   "h_bet" + NTYPE[t], "h_b" + NTYPE[t],
                                   f"h{a}_xh_{t}", f"h{a}_z_{t}",
                                   f"h{a}_pre_{t}", f"h{a}_rstd_{t}"],
                         n, H, 1e-5, b)
                out = f"h{a}_out_{t}"
                if self.dropout == 0.0 or self.eval_mode:
                    dev.dispatch(cp, "sm_lky", [f"h{a}_pre_{t}", out],
                                 U(n * H, fbits(self.slope), stride), gr,
                                 scope=b)
                else:
                    # apply_out ends on the mask (base_layers.py:165-174:
                    # layernorm, bias, activation, dropout). The unmasked
                    # activation lands in the scratch the backward also uses;
                    # the head reads only the masked one.
                    dev.dispatch(cp, "sm_lky", [f"h{a}_pre_{t}", f"h_tmp_{t}"],
                                 U(n * H, fbits(self.slope), stride), gr,
                                 scope=b)
                    dev.dispatch(cp, "sm_dm", [f"h{a}_dm_{t}"],
                                 U(n * H, self._dm_seed(a, t), stride,
                                   fbits(1.0 - self.dropout)), gr, scope=b)
                    dev.dispatch(cp, "mul",
                                 [f"h_tmp_{t}", f"h{a}_dm_{t}", out],
                                 U(n * H, stride), gr, scope=b)
        cp.end()
        dev.submit(enc)

    # ---- backward ------------------------------------------------------
    def backward(self, dout_gene, dout_cell):
        dev, b = self.dev, self.b
        H = self.H
        enc = dev.create_command_encoder()
        cp = dev.pass_(enc)
        slope = fbits(self.slope)
        for a in reversed(range(self.apps)):
            first = (a == self.apps - 1)
            dout = {"cell": dout_cell if first else f"h{a + 1}_din_cell",
                    "gene": dout_gene if first else f"h{a + 1}_din_gene"}
            acc = 0 if first else 1
            for t, n in self.n.items():
                gr, stride = dev.grid(n * H)
                din = dout[t]
                if self.dropout > 0.0:
                    # the same mask, on the way in only: the leaky
                    # derivative is still taken at the unmasked pre-activation
                    dev.dispatch(cp, "mul",
                                 [dout[t], f"h{a}_dm_{t}", f"h_tmp_{t}"],
                                 U(n * H, stride), gr, scope=b)
                    din = f"h_tmp_{t}"
                dev.dispatch(cp, "sm_lkyb", [f"h{a}_pre_{t}", din,
                                             f"h{a}_dp_{t}"],
                             U(n * H, slope, stride), gr, scope=b)
                dev.dispatch(cp, "sm_csum",
                             [f"h{a}_dp_{t}", "gh_b" + NTYPE[t]],
                             U(n, H, acc), H, scope=b)
                dev.dispatch(cp, "mul",
                             [f"h{a}_dp_{t}", f"h{a}_xh_{t}",
                              f"h_tmp_{t}"], U(n * H, stride), gr, scope=b)
                dev.dispatch(cp, "sm_csum",
                             [f"h_tmp_{t}", "gh_gam" + NTYPE[t]],
                             U(n, H, acc), H, scope=b)
                dev.dispatch(cp, "sm_csum",
                             [f"h{a}_dp_{t}", "gh_bet" + NTYPE[t]],
                             U(n, H, acc), H, scope=b)
                _lnb(dev, cp, [f"h{a}_dp_{t}", f"h{a}_xh_{t}",
                                    f"h{a}_rstd_{t}", "h_gam" + NTYPE[t],
                                    f"h{a}_dy_{t}"], n, H, b)
            # one backward per relation; the source gradient accumulates
            # across the relations that share a source node type
            seen = set()
            for _, tag, st, dt in self.rel:
                n_dt, n_st = self.n[dt], self.n[st]
                gr, stride = dev.grid(n_dt * H)
                dev.dispatch(cp, "sm_axpyr",
                             [f"h{a}_dy_{dt}", f"h_{tag}_INV",
                              f"h{a}_daw_{tag}"],
                             U(n_dt * H, H, stride, 0), gr, scope=b)
                dev.dw_gemm(cp, f"h{a}_agg_{tag}", f"h{a}_daw_{tag}",
                            "gh_W_" + tag, H, H, n_dt, acc=acc, scope=b)
                dev.gemm(cp, f"h{a}_daw_{tag}", "h_W_" + tag,
                         f"h{a}_dagg_{tag}", n_dt, H, H, A=(H, 1),
                         B=(1, H), scope=b)
                din = f"h{a}_din_{st}"
                _rsum(dev, cp, [f"h_{tag}_DST", f"h_{tag}_SS", f"h_{tag}_ES",
                                f"h{a}_dagg_{tag}", din], n_st, H,
                      1 if st in seen else 0, b)
                seen.add(st)
        cp.end()
        dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def tensors(self):
        H = self.H
        get = lambda n, s: self.dev.read(n, s, self.b)          # noqa: E731
        out = {}
        for a in range(self.apps):
            for _, tag, _, dt in self.rel:
                n = self.n[dt]
                out[f"a{a}_agg_{tag}"] = get(f"h{a}_agg_{tag}", (n, H))
                out[f"a{a}_aw_{tag}"] = get(f"h{a}_aw_{tag}", (n, H))
            for t, n in self.n.items():
                for nm in ("y", "xh", "pre", "out", "dp", "dy"):
                    out[f"a{a}_{nm}_{t}"] = get(f"h{a}_{nm}_{t}", (n, H))
                out[f"a{a}_rstd_{t}"] = get(f"h{a}_rstd_{t}", (n,))
        return out

    def grads(self):
        H = self.H
        get = lambda n, s: self.dev.read(n, s, self.b)          # noqa: E731
        out = {k: get("g" + k, self.pshape[k]) for k in self.init}
        for t, n in self.n.items():
            out["din_" + t] = get(f"h0_din_{t}", (n, H))
        return out

    def params(self):
        return {k: self.dev.read(k, v.shape, self.b)
                for k, v in self.init.items()}

    def apply(self, stat="stat"):
        self.t += 1
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        _adam_step(self.dev, cp, self.b, self.pgrad, self.pshape,
                   self.t, self.lr, self.wd, stat)
        cp.end()
        self.dev.submit(enc)

    update = apply


class CGGC:
    """``CGGCNet.forward`` (cggc.py:187-210) as one device-side step.

    One step is five calls: ``embed.forward``, ``hidden.forward`` (both
    applications), ``head.run`` (its forward and backward), then
    ``hidden.backward`` and ``embed.backward`` -- the two backwards upstream's
    autograd would run in reverse order.  The head reads the hidden block's
    last output by name
    (``GATHead.xg``/``xc``), so no tensor is copied between modules, and the
    head's ``DHG``/``DHC`` are registered under two aliases for the hidden
    block's backward to consume.

    ``edges`` maps a relation name to ``(src type, dst type, src, dst)``; it
    must contain ``express`` and ``self_loop_cell`` (the embed layer) and
    ``expressed_by`` (the head).  ``update`` steps every module's parameters
    with one encoder and one bias-correction clock, the shape
    ``stagate_epoch.Epoch.apply`` has, so a joint clip could be added where
    ``stat`` is read.
    """

    def __init__(self, dev, n_cell, n_gene, n_feat, H, heads, n_class, edges,
                 seed=0, eps=0.1, slope=0.05, lr=3e-4, wd=1e-2,
                 dropout_hidden=0.0, dropout_attn=0.0):
        self.dev = dev
        ex, sl, eb = edges["express"], edges["self_loop_cell"], \
            edges["expressed_by"]
        self.embed = EmbedLayer(dev, n_cell, n_gene, n_feat, H, ex[2:],
                                sl[2:], seed=seed, slope=slope, lr=lr, wd=wd,
                                dropout=dropout_hidden)
        self.hidden = HiddenBlock(dev, n_cell, n_gene, H, edges,
                                  seed=seed + 1, slope=slope, lr=lr, wd=wd,
                                  dropout=dropout_hidden)
        self.head = GATHead(dev, n_cell, n_gene, H, heads, n_class,
                            eb[2], eb[3], seed=seed + 2, eps=eps,
                            lr=lr, wd=wd, attn_dropout=dropout_attn)
        self.head.xg, self.head.xc = self.hidden.out_gene, self.hidden.out_cell
        # eval-mode forward: upstream's scoring calls ``model.train(False)``
        # (infer_for_nodes), so the scored logits drop no unit; training keeps
        # the masks. ``set_eval`` is the one switch; ``forward`` reads it.
        self.eval_mode = False
        # the head's input gradients, for the hidden block's backward
        dev.register({"sm_dh_gene": self.head.b["DHG"],
                      "sm_dh_cell": self.head.b["DHC"]})

    # ---- inputs --------------------------------------------------------
    def set_inputs(self, X, labels, weights):
        self.embed.set_input(X)
        self.head.set_labels(labels, weights)

    def set_rows(self, rows):
        """Which cells the loss is over this step; ``None`` is the whole graph."""
        self.head.set_rows(rows)

    # ---- the step ------------------------------------------------------
    def set_eval(self, flag=True):
        """Put all three layers in eval mode (dropout off), or back in train
        mode. Upstream scores in eval mode: ``infer_for_nodes`` calls
        ``model.train(False)`` before reading the logits."""
        self.eval_mode = bool(flag)
        self.embed.eval_mode = self.eval_mode
        self.hidden.eval_mode = self.eval_mode
        self.head.eval_mode = self.eval_mode

    def forward(self):
        """Forward through all three layers; the logits and the loss are the
        head's.  The head's backward is not run here."""
        self.embed.eval_mode = self.eval_mode
        self.hidden.eval_mode = self.eval_mode
        self.head.eval_mode = self.eval_mode
        self.embed.forward()
        self.hidden.forward()
        self.head.run(stop="forward")

    def run(self, update=True):
        """Forward, backward, and (by default) one Adam step per module."""
        self.embed.forward()
        self.hidden.forward()
        self.head.run()
        self.hidden.backward(dout_gene="sm_dh_gene", dout_cell="sm_dh_cell")
        self.embed.backward(dout_gene=self.hidden.din_gene,
                            dout_cell=self.hidden.din_cell)
        if update:
            self.update()

    step = run

    def update(self):
        enc = self.dev.create_command_encoder()
        cp = self.dev.pass_(enc)
        for m in (self.embed, self.hidden, self.head):
            m.t += 1
            _adam_step(self.dev, cp, m.b, m.pgrad, m.pshape,
                       m.t, m.lr, m.wd)
        cp.end()
        self.dev.submit(enc)

    # ---- readouts ------------------------------------------------------
    def loss(self):
        return self.head.loss()

    def logits(self):
        return self.head.logits()

    def tensors(self):
        out = {"e_" + k: v for k, v in self.embed.tensors().items()}
        out.update({"h_" + k: v for k, v in self.hidden.tensors().items()})
        out.update({"hd_" + k: v for k, v in self.head.tensors().items()})
        return out

    def grads(self):
        """Every parameter gradient plus both input gradients.  The keys are
        the modules' own (already prefixed) parameter names, with the head's
        under ``hd_``."""
        out = dict(self.embed.grads())
        out.update(self.hidden.grads())
        out.update({"hd_" + k: v for k, v in self.head.grads().items()})
        return out

    def params(self):
        out = dict(self.embed.params())
        out.update(self.hidden.params())
        out.update({"hd_" + k: v for k, v in self.head.params().items()})
        return out
