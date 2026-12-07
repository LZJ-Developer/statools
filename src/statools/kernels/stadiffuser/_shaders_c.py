"""The remaining backward and optimiser WGSL: resampling, sums, AdamW."""

from statools.kernels.stadiffuser._notes import B1, B2, HDR1, SLOTS

# Downsample1d backward: dX[m] += K[j] dY[o] for every (o, j) whose reflect-
# mapped tap 2o+j-3 lands on m. A gather (not a scatter) because two taps of
# different o can map onto the same m at the border, and f32 adds are not
# atomic.
DOWNB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = C, d = grid stride
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let row = x / (p.b * p.c);
    let rem = x % (p.b * p.c);
    let l = rem / p.c;
    let c = rem % p.c;
    let lo = p.b / 2u;
    var acc: f32 = 0.0;
    for (var o: u32 = 0u; o < lo; o = o + 1u) {
      for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        var q = i32(o * 2u + j) - 3;
        if (q < 0) { q = -q; }
        if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
        if (u32(q) == l) {
          acc = acc + DY[(row * lo + o) * p.c + c] * K[j];
        }
      }
    }
    O[x] = acc;
    x = x + p.d;
  }
}
"""

# Upsample1d backward, the same gather with the transposed conv's tap the
# other way: dX[m] += 2 K[j] dY[o] over the o, j the forward read for m.
UPB = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = L, c = C, d = grid stride
@group(0) @binding(1) var<storage, read> DY: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    let row = x / (p.b * p.c);
    let rem = x % (p.b * p.c);
    let l = rem / p.c;
    let c = rem % p.c;
    var acc: f32 = 0.0;
    for (var o: u32 = 0u; o < 2u * p.b; o = o + 1u) {
      for (var j: u32 = 0u; j < 8u; j = j + 1u) {
        let num = i32(o) + 7 - i32(j);
        if (num % 2 == 0) {
          var q = num / 2 - 2;
          if (q < 0) { q = -q; }
          if (q >= i32(p.b)) { q = 2 * i32(p.b) - 2 - q; }
          if (q >= 0 && u32(q) == l) {
            acc = acc + DY[(row * 2u * p.b + o) * p.c + c] * K[j];
          }
        }
      }
    }
    O[x] = acc;
    x = x + p.d;
  }
}
"""

# One side of a channel concatenation: O = X[:, :, base : base+oc].
SLICE1D = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = out channels, c = in channels, d = base, e = grid stride
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var x: u32 = g.x;
  loop {
    if (x >= p.a) { break; }
    O[x] = X[(x / p.b) * p.c + p.d + (x % p.b)];
    x = x + p.e;
  }
}
"""

# Transpose an (M, N) row-major tensor. The gemm operands the forward keeps in
# ``t:`` buffers have to be rebuilt after every optimiser step.
TRANS = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = total, b = M, c = N, d = stride
@group(0) @binding(1) var<storage, read> I: array<f32>;
@group(0) @binding(2) var<storage, read_write> O: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  var i: u32 = g.x;
  loop {
    if (i >= p.a) { break; }
    let m = i % p.b;
    let n = i / p.b;
    O[i] = I[m * p.c + n];
    i = i + p.d;
  }
}
"""

def adamw8() -> str:
    """``sd_adamw8``: torch's AdamW update over ``SLOTS`` tensors at once.

    The step spends 316 dispatches on the optimiser because every parameter is
    its own buffer and descriptor arrays are not available here (naga rejects
    ``STORAGE_BUFFER_BINDING_ARRAY``: "Capability STORAGE_BUFFER_BINDING_ARRAY
    is not supported"). What *is* available is a lot of bindings per group, so
    a chunk of ``SLOTS`` keys becomes one dispatch whose grid's y picks the
    slot. Slots past the chunk's size bind a scratch buffer with length 0 and
    retire immediately. ``Train`` and ``Autoencoder`` share this table and
    ``_opt``'s launcher, so the denoiser and stage 1 run one update rule.
    """
    b1, b1m = f"{B1:g}", f"{1 - B1:g}"
    b2, b2m = f"{B2:g}", f"{1 - B2:g}"
    binds = ['@group(0) @binding(0) var<uniform> p: P;   // b = ff(lr), c = ff(wd), d = ff(1-b1^t), e = ff(1-b2^t)',
             '@group(0) @binding(1) var<storage, read> LEN: array<u32>;',
             '@group(0) @binding(2) var<storage, read> S: array<f32>;   // S[2] = clip scale']
    update = (
        '    if (i >= LEN[{k}u]) {{ return; }}\n'
        '    let gr = G{k}[i] * S[2];\n'
        f'    let m = {b1} * M{{k}}[i] + {b1m} * gr;\n'
        f'    let v = {b2} * V{{k}}[i] + {b2m} * gr * gr;\n'
        '    M{k}[i] = m;\n'
        '    V{k}[i] = v;\n'
        '    let lr = ff(p.b);\n'
        '    W{k}[i] = W{k}[i] * (1.0 - lr * ff(p.c))\n'
        '           - (lr / ff(p.d)) * (m / (sqrt(v / ff(p.e)) + 1e-8));\n')
    arms = []
    for k in range(SLOTS):
        base = 3 + 4 * k
        binds += [f'@group(0) @binding({base}) var<storage, read_write> W{k}: array<f32>;',
                  f'@group(0) @binding({base + 1}) var<storage, read_write> M{k}: array<f32>;',
                  f'@group(0) @binding({base + 2}) var<storage, read_write> V{k}: array<f32>;',
                  f'@group(0) @binding({base + 3}) var<storage, read> G{k}: array<f32>;']
        head = (f'  if (s == {k}u) {{\n' if k == 0
                else f'  else if (s == {k}u) {{\n')
        arms.append(head + update.format(k=k) + '  }')
    return (HDR1 + '\n'.join(binds) + """

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let s = g.y;
  let i = g.x;
""" + '\n'.join(arms) + """
}
""")


def sq1_8() -> str:
    """``sd_sq18``: ``SLOTS`` sum-of-squares reductions in one dispatch."""
    binds = ['@group(0) @binding(0) var<uniform> p: P;   // a = slots in use',
             '@group(0) @binding(1) var<storage, read> LEN: array<u32>;',
             '@group(0) @binding(2) var<storage, read_write> PART: array<f32>;',
             '@group(0) @binding(3) var<storage, read> OFF: array<u32>;']
    for k in range(SLOTS):
        binds.append(f'@group(0) @binding({4 + k}) var<storage, read> G{k}: array<f32>;')
    reduce = (
        '    var acc: f32 = 0.0;\n'
        '    for (var i: u32 = li.x; i < LEN[{k}u]; i = i + 64u) {{ acc = acc + G{k}[i] * G{k}[i]; }}\n'
        '    t[li.x] = acc;\n'
        '    workgroupBarrier();\n'
        '    var step: u32 = 32u;\n'
        '    loop {{\n'
        '      if (step == 0u) {{ break; }}\n'
        '      if (li.x < step) {{ t[li.x] = t[li.x] + t[li.x + step]; }}\n'
        '      workgroupBarrier();\n'
        '      step = step / 2u;\n'
        '    }}\n'
        '    if (li.x == 0u) {{ PART[OFF[{k}u]] = t[0]; }}\n')
    arms = []
    for k in range(SLOTS):
        head = (f'  if (wg.y == {k}u) {{\n' if k == 0
                else f'  else if (wg.y == {k}u) {{\n')
        arms.append(head + reduce.format(k=k) + '  }')
    return (HDR1 + '\n'.join(binds) + """

var<workgroup> t: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>,
        @builtin(local_invocation_id) li: vec3<u32>) {
  if (wg.y >= p.a) { return; }
""" + '\n'.join(arms) + """
}
""")


# Loss mean, gradient norm and clip scale -- core's FINAL takes exactly six
# partial buffers and this model has one per tensor, so the partials live in
# one flat array instead.
FINALN = HDR1 + r"""
@group(0) @binding(0) var<uniform> p: P;   // a = loss partials, b = ff(max_norm), c = tensors, d = loss len
@group(0) @binding(1) var<storage, read> PL: array<f32>;
@group(0) @binding(2) var<storage, read> PT: array<f32>;
@group(0) @binding(3) var<storage, read_write> S: array<f32>;
var<workgroup> tl: array<f32, 64>;
var<workgroup> ts: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) li: vec3<u32>) {
  var loss: f32 = 0.0;
  var sq: f32 = 0.0;
  for (var i: u32 = li.x; i < p.a; i = i + 64u) { loss = loss + PL[i]; }
  for (var i: u32 = li.x; i < p.c; i = i + 64u) { sq = sq + PT[i]; }
  tl[li.x] = loss;
  ts[li.x] = sq;
  workgroupBarrier();
  var step: u32 = 32u;
  loop {
    if (step == 0u) { break; }
    if (li.x < step) {
      tl[li.x] = tl[li.x] + tl[li.x + step];
      ts[li.x] = ts[li.x] + ts[li.x + step];
    }
    workgroupBarrier();
    step = step / 2u;
  }
  if (li.x != 0u) { return; }
  let nrm = sqrt(ts[0]);
  S[0] = tl[0] / f32(p.d);
  S[1] = nrm;
  S[2] = min(1.0, ff(p.b) / (nrm + 1e-6));
}
"""
