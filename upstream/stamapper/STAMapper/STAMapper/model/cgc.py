# -*- coding: utf-8 -*-
"""
Created on Tue Mar 16 14:11:14 2021

@author: Xingyan Liu
"""

from typing import Union, Sequence, Optional
import logging

import dgl
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from .base_layers import GeneralRGCLayer  # , HeteroLayerNorm
from .base_layers import BaseMixConvLayer

from .loss import LabelSmoothingCrossEntropy
from .hidden import HiddenRRGCN, HiddenRGCN
from .cggc import CGGCNet


# In[]
def detach2numpy(x):
    if isinstance(x, th.Tensor):
        x = x.cpu().clone().detach().numpy()
    return x


# In[]
class CGCNet(CGGCNet):
    """
    Cell-Gene-Cell graph neural network (used when features are 1-to-1 aligned)

    Graph Convolutional Network for cell-gene Heterogeneous graph,
    with edges named as:

    * ('cell', 'express', 'gene'):        ov_adj
    * ('gene', 'expressed_by', 'cell'):   ov_adj.T
    * ('cell', 'self_loop_cell', 'cell'): sparse.eye(n_cells)

    Notes
    -----
    * gene embeddings are computed from cells;
    * weight sharing across hidden layers is allowed by setting
      ``share_hidden_weights`` as ``True``.
    * attention can be applied on the last layer (`self.cell_classifier`);
    * the graph for the embedding layer and the hidden layers can be different.

    Parameters
    ----------

    g_or_canonical_etypes: dgl.DGLGraph or a list of 3-length-tuples
        if provide a list of tuples, each of the tuples should be like
        ``(node_type_source, edge_type, node_type_destination)``.

    in_dim_dict: Dict[str, int]
        Input dimensions for each node-type
    h_dim: int
        number of dimensions of the hidden states
    h_dim_add: Optional[int or Tuple]
        if provided, an extra hidden layer will be add before the classifier
    out_dim: int
        number of classes (e.g., cell types)
    num_hidden_layers: int
        number of hidden layers
    norm: str
        normalization method for message aggregation, should be one of
        {'none', 'both', 'right', 'left'} (Default: 'right')
    use_weight: bool
        True if a linear layer is applied after message passing. Default: True
    dropout_feat: float
        dropout-rate for the input layer
    dropout: float
        dropout-rate for the hidden layer
    negative_slope: float
        negative slope for ``LeakyReLU``
    batchnorm_ntypes: List[str]
        specify the node types to apply BatchNorm (Default: None)
    layernorm_ntypes: List[str]
        specify the node types to apply ``LayerNorm``
    out_bias: bool
        whether to use the bias on the output classifier
    rel_names_out: a list of tuples or strings
        names of the output relations; if not provided, use all the relations
        of the graph.
    share_hidden_weights: bool
        whether to share the graph-convolutional weights across hidden layers
    attn_out: bool
        whether to use attentions on the output layer
    kwdict_outgat: Dict
        a dict of key-word parameters for the output graph-attention layers
    share_layernorm: bool
        whether to share the LayerNorm across hidden layers
    residual: bool
        whether to use the residual connection between the embedding layer and
        the last hidden layer. This operation may NOT be helpful in
        transfer-learning scenario. (Default: False)

    See Also
    --------
    CGGCNet

    """

    def __init__(self, **kwargs):
        super(CGCNet, self).__init__(**kwargs)
