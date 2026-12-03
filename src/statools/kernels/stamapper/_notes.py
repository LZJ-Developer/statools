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
from statools.kernels.core import HDR

__all__ = ["HDR", "HIDDEN_RELS", "HIDDEN_TAGS", "NTYPE"]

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
