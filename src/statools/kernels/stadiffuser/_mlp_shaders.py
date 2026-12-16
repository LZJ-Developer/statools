"""Pointwise operations for the conditional residual MLP."""

from statools.kernels.stadiffuser._notes import HDR1


def elementwise(inputs, outputs, body):
    text = HDR1 + "@group(0) @binding(0) var<uniform> p: P;\n"
    for i, name in enumerate(inputs + outputs, 1):
        mode = "read" if name in inputs else "read_write"
        text += f"@group(0) @binding({i}) var<storage,{mode}> {name}: array<f32>;\n"
    return (
        text
        + """
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  for (var i = g.x; i < p.a; i += p.b) {
"""
        + body
        + """
  }
}
"""
    )


SHADERS = {
    "sd_cond": elementwise(
        "ST",
        "O",
        """
    let r = i / 80u;
    let c = i % 80u;
    if (c < 64u) { O[i] = S[r*p.c + c%p.c]; }
    else { O[i] = T[r*p.d + c-64u]; }
""",
    ),
    "sd_silu": elementwise(
        "X",
        "O",
        """
    O[i] = X[i] / (1.0 + exp(-X[i]));
""",
    ),
    "sd_silub": elementwise(
        "X",
        "G",
        """
    let s = 1.0 / (1.0 + exp(-X[i]));
    G[i] *= s * (1.0 + X[i]*(1.0-s));
""",
    ),
    "sd_mod": elementwise(
        "XA",
        "O",
        """
    let j = i + (i / p.c)*p.c;
    O[i] = X[i]*(1.0+A[j]) + A[j+p.c];
""",
    ),
    "sd_modb": elementwise(
        "XAG",
        "DY",
        """
    let j = i + (i / p.c)*p.c;
    D[j] = G[i]*X[i];
    D[j+p.c] = G[i];
    Y[i] = G[i]*(1.0+A[j]);
""",
    ),
}
