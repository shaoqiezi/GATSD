import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv




class GCNConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 improved: bool = False, cached: bool = False,
                 add_self_loops: bool = True, normalize: bool = True,
                 bias: bool = True, **kwargs):
        super(GCNConv, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.cached = cached
        self.normalize = normalize
        self.add_self_loops = add_self_loops

        self._cached_edge_index = None
        self._cached_adj_t = None

        self.weight = nn.Parameter(torch.Tensor(in_channels, out_channels))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()
        self.gat1 = GATConv(in_channels, out_channels, heads=1)

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        # if self.bias is not None:
        #     nn.init.xavier_uniform_(self.bias)
        self._cached_edge_index = None
        self._cached_adj_t = None

    def forward(self, x, edge_index, edge_weight):
        edge_index = edge_index.to_dense()
        edge_index = torch.nonzero(edge_index, as_tuple=True)
        edge_index = torch.tensor([t.tolist() for t in edge_index])
        edge_index = edge_index.cuda() if x.is_cuda else edge_index
        out = self.gat1(x, edge_index)
        if self.bias is not None:
            out += self.bias
        return out




    def __repr__(self):
        return '{}({}, {})'.format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)