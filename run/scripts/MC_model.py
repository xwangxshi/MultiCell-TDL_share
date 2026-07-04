"""
This file contains:
1. a MLP base model
2. a graph encoder base model
3. MC2: a model for time regression task
4. MC_binary: a model for binary classification task and bulk task
"""

import torch
import torch.nn as nn
from torch.nn import Module
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, TransformerConv, LayerNorm
from torch_geometric.utils import scatter
import math
from sklearn.metrics import roc_auc_score

# ---------------------------------
#   1. Base MLP model
# ---------------------------------
class MLP(nn.Module):
    def __init__(self, in_channels, hidden_sizes, out_channels, dropout=0.0):
        super(MLP, self).__init__()
        self.mlp_blocks = nn.ModuleList()
        self.residuals = nn.ModuleList()
        self.in_norm = nn.LayerNorm(in_channels)
        self.in_dropout = nn.Dropout(p=dropout)
        self.out_projection = nn.Linear(hidden_sizes[-1], out_channels)
        hidden_sizes = [in_channels] + hidden_sizes
        for idx, (in_ch, out_ch) in enumerate(
            zip(hidden_sizes[:-1], hidden_sizes[1:])
        ):
            self.mlp_blocks.append(nn.Sequential(
                nn.Linear(in_ch, out_ch),
                nn.LayerNorm(out_ch),
                nn.ReLU(),
                nn.Dropout(p=dropout)
            ))
            # add residual connections
            self.residuals.append(nn.Linear(in_ch, out_ch))

    def forward(self, x, add_in_norm=True):
        if add_in_norm:
            x = self.in_norm(x)
            x = self.in_dropout(x)

        for i in range(len(self.mlp_blocks)):
            res = self.residuals[i](x)
            x   = self.mlp_blocks[i](x)
            x   = x + res
        return self.out_projection(x)


# ---------------------------------
#   2. Base encoder model
# ---------------------------------
class SinusoidalPosEmb(Module):
    def __init__(self, dim, theta = 10000, scale_factor = 1e3):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.scale_factor = scale_factor

    def forward(self, x):
        """
        :param x: [N,1]
        :return: emb [N,dim]
        """
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb) # (dim/2,)
        emb = self.scale_factor * x * emb[None, :] # (N, dim/2)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class GT(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_layers,heads,dropout,edge_dim,
                 time_emb_type = None, time_emb_dim = None):
        super().__init__()

        self.time_emb_type = time_emb_type
        if time_emb_type == "sinusoidal":
            self.time_embedding = nn.Sequential(SinusoidalPosEmb(dim = time_emb_dim),
                                                nn.Linear(time_emb_dim, time_emb_dim),
                                                nn.GELU())

            self.denses = nn.ModuleList()
            for _ in range(num_layers - 1):
                self.denses.append(nn.Linear(time_emb_dim, heads * hidden_channels))

        self.convs = torch.nn.ModuleList()
        self.convs.append(TransformerConv(in_channels, hidden_channels, heads, beta = True, dropout=dropout, edge_dim=edge_dim))
        for _ in range(num_layers - 2):
            self.convs.append(
                TransformerConv(heads * hidden_channels, hidden_channels, heads, beta = True, dropout=dropout, edge_dim=edge_dim))

        self.layernorms = torch.nn.ModuleList()
        self.layernorms.append(LayerNorm(hidden_channels * heads))
        for _ in range(num_layers - 2):
            self.layernorms.append(LayerNorm(hidden_channels * heads))

        self.conv_last = TransformerConv(heads * hidden_channels, hidden_channels, heads, beta = True, dropout=dropout, edge_dim=edge_dim)
        self.out_channels = heads * hidden_channels

    def forward(self, x, edge_index, edge_attr, t_vec = None):

        if t_vec is not None and self.time_emb_type == "sinusoidal":
            t_embeded = self.time_embedding(t_vec)
        elif t_vec is not None and self.time_emb_type == "concat":
            x = torch.hstack((x, t_vec))

        for i, (conv, layernorm) in enumerate(zip(self.convs, self.layernorms)):
            x = conv(x, edge_index, edge_attr)

            if t_vec is not None and self.time_emb_type == "sinusoidal":
                dense = self.denses[i]
                x += dense(t_embeded)

            x = layernorm(x)
            x = F.relu(x)

        x = self.conv_last(x, edge_index, edge_attr)
        return x


def select_valid_edges(edge_index, edge_attr, edge_is_valid):
    if edge_is_valid is None:
        return edge_index, edge_attr

    edge_is_valid = edge_is_valid.to(dtype=torch.bool, device=edge_index.device).view(-1)
    if bool(edge_is_valid.all()):
        return edge_index, edge_attr
    return edge_index[:, edge_is_valid], edge_attr[edge_is_valid]


class FaceToEdgeUpdate(nn.Module):
    """Cheap face-to-edge update using incidence MLP messages and scatter mean."""

    def __init__(self, hidden_channels, dropout=0.0):
        super().__init__()
        self.message_mlp = nn.Sequential(
            nn.Linear(3 * hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.norm = nn.LayerNorm(hidden_channels)

    def forward(self, edge_attr, face_attr, face_edge_index, face_edge_attr, edge_is_valid=None):
        if face_edge_index is None or face_edge_attr is None or face_attr is None:
            return edge_attr
        if face_edge_index.numel() == 0 or face_attr.size(0) == 0:
            return edge_attr

        face_ids = face_edge_index[0]
        edge_ids = face_edge_index[1]
        valid_incidence = torch.ones(edge_ids.size(0), dtype=torch.bool, device=edge_ids.device)
        if edge_is_valid is not None:
            edge_is_valid = edge_is_valid.to(dtype=torch.bool, device=edge_ids.device).view(-1)
            valid_incidence = edge_is_valid[edge_ids]

        if not bool(valid_incidence.any()):
            return edge_attr

        face_ids = face_ids[valid_incidence]
        edge_ids = edge_ids[valid_incidence]
        incidence_attr = face_edge_attr[valid_incidence]

        msg_input = torch.cat((face_attr[face_ids], edge_attr[edge_ids], incidence_attr), dim=-1)
        messages = self.message_mlp(msg_input)
        aggregated = scatter(messages, edge_ids, dim=0, dim_size=edge_attr.size(0), reduce="mean")

        update = self.update_mlp(torch.cat((edge_attr, aggregated), dim=-1))
        updated_edge_attr = edge_attr.clone()
        edge_has_message = torch.zeros(edge_attr.size(0), dtype=torch.bool, device=edge_attr.device)
        edge_has_message[edge_ids] = True
        if edge_is_valid is not None:
            valid_edges = edge_is_valid.to(dtype=torch.bool, device=edge_attr.device).view(-1)
            edge_has_message = edge_has_message & valid_edges
        updated_edge_attr[edge_has_message] = self.norm(edge_attr[edge_has_message] + update[edge_has_message])
        return updated_edge_attr


class HigherOrderGT(torch.nn.Module):
    """Repeated face->edge MLP aggregation followed by edge-conditioned node GT."""

    def __init__(self, in_channels, hidden_channels, num_layers, heads, dropout, edge_dim,
                 time_emb_type=None, time_emb_dim=None):
        super().__init__()

        self.time_emb_type = time_emb_type
        if time_emb_type == "sinusoidal":
            self.time_embedding = nn.Sequential(SinusoidalPosEmb(dim=time_emb_dim),
                                                nn.Linear(time_emb_dim, time_emb_dim),
                                                nn.GELU())
            self.denses = nn.ModuleList()
            for _ in range(num_layers - 1):
                self.denses.append(nn.Linear(time_emb_dim, heads * hidden_channels))

        self.face_to_edge_updates = nn.ModuleList()
        for _ in range(num_layers):
            self.face_to_edge_updates.append(FaceToEdgeUpdate(edge_dim, dropout=dropout))

        self.convs = torch.nn.ModuleList()
        self.convs.append(TransformerConv(in_channels, hidden_channels, heads, beta=True, dropout=dropout, edge_dim=edge_dim))
        for _ in range(num_layers - 2):
            self.convs.append(
                TransformerConv(heads * hidden_channels, hidden_channels, heads, beta=True, dropout=dropout, edge_dim=edge_dim))

        self.layernorms = torch.nn.ModuleList()
        self.layernorms.append(LayerNorm(hidden_channels * heads))
        for _ in range(num_layers - 2):
            self.layernorms.append(LayerNorm(hidden_channels * heads))

        self.conv_last = TransformerConv(heads * hidden_channels, hidden_channels, heads, beta=True, dropout=dropout, edge_dim=edge_dim)
        self.out_channels = heads * hidden_channels

    def forward(self, x, edge_index, edge_attr, face_attr, face_edge_index, face_edge_attr,
                edge_is_valid=None, t_vec=None):
        if t_vec is not None and self.time_emb_type == "sinusoidal":
            t_embeded = self.time_embedding(t_vec)
        elif t_vec is not None and self.time_emb_type == "concat":
            x = torch.hstack((x, t_vec))

        for i, (conv, layernorm) in enumerate(zip(self.convs, self.layernorms)):
            edge_attr = self.face_to_edge_updates[i](edge_attr, face_attr, face_edge_index, face_edge_attr, edge_is_valid)
            message_edge_index, message_edge_attr = select_valid_edges(edge_index, edge_attr, edge_is_valid)
            x = conv(x, message_edge_index, message_edge_attr)

            if t_vec is not None and self.time_emb_type == "sinusoidal":
                dense = self.denses[i]
                x += dense(t_embeded)

            x = layernorm(x)
            x = F.relu(x)

        edge_attr = self.face_to_edge_updates[-1](edge_attr, face_attr, face_edge_index, face_edge_attr, edge_is_valid)
        message_edge_index, message_edge_attr = select_valid_edges(edge_index, edge_attr, edge_is_valid)
        x = self.conv_last(x, message_edge_index, message_edge_attr)
        return x



# -----------------------------------
# 3. Model for time-until-event task
# -----------------------------------

class MC2(torch.nn.Module):
    def __init__(self, in_channels, edge_dim, face_dim, face_edge_dim,
                 feature_num, hidden_channels,
                 encoder_layers, heads, encoder_dropout,
                 HO_hidden_channels=None,
                 out_layers = 3, out_dropout = 0.3,
                 node_type_mode = None,
                 time_emb_type = None,
                 time_emb_dim = None):
        super().__init__()

        HO_hidden_channels = hidden_channels if HO_hidden_channels is None else HO_hidden_channels
        self.node_type_mode = node_type_mode
        if node_type_mode == "use":
            self.embedding = nn.Embedding(7, feature_num)  # if used, note that node types is torch.long range [0,1,2,3,4,5,6]

        self.in_mlp_node = MLP(in_channels, [feature_num, feature_num], out_channels = feature_num, dropout = 0.0)
        self.in_mlp_edge = MLP(edge_dim, [HO_hidden_channels, HO_hidden_channels], out_channels=HO_hidden_channels, dropout=0.0)
        self.in_mlp_face = MLP(face_dim, [HO_hidden_channels, HO_hidden_channels], out_channels=HO_hidden_channels, dropout=0.0)
        self.in_mlp_face_edge = MLP(face_edge_dim, [HO_hidden_channels, HO_hidden_channels], out_channels=HO_hidden_channels, dropout=0.0)

        if time_emb_type == "concat":
            encoder_in_ch = feature_num + 1
        else:
            encoder_in_ch = feature_num

        # encoder has time injection
        self.encoder = HigherOrderGT(in_channels=encoder_in_ch, hidden_channels=hidden_channels,
                                     num_layers=encoder_layers, heads=heads,
                                     dropout=encoder_dropout, edge_dim=HO_hidden_channels,
                                     time_emb_type=time_emb_type, time_emb_dim=time_emb_dim)

        self.in_norm = nn.LayerNorm(heads * hidden_channels)

        # output heads do not take time injection
        self.out_head1 = GT(in_channels = heads * hidden_channels, hidden_channels = hidden_channels,
                            num_layers = out_layers, heads = heads,
                            dropout = out_dropout, edge_dim = HO_hidden_channels)

        self.out_head2 = GT(in_channels = heads * hidden_channels, hidden_channels = hidden_channels,
                            num_layers = out_layers, heads = heads,
                            dropout = out_dropout, edge_dim = HO_hidden_channels)

        self.out_head3 = GT(in_channels = heads * hidden_channels, hidden_channels = hidden_channels,
                            num_layers = out_layers, heads = heads,
                            dropout = 0.4, edge_dim = HO_hidden_channels)

        self.out_mlp1 = MLP(heads * hidden_channels, [hidden_channels, hidden_channels // 2], 1, dropout = 0.0)
        self.out_mlp2 = MLP(heads * hidden_channels, [hidden_channels, hidden_channels // 2], 1, dropout = 0.0)
        self.out_mlp3 = MLP(heads * hidden_channels, [hidden_channels, hidden_channels // 2], 1, dropout = 0.0)


    def decode(self, z, edge_index_sub, agg_type = "mlp"):
        # from hidden node to edge
        if agg_type == "sum":
            value = (z[edge_index_sub[0]] * z[edge_index_sub[1]]).sum(dim=1)
        elif agg_type == "mlp":
            value = (z[edge_index_sub[0]] * z[edge_index_sub[1]])
            value = self.out_mlp1(value)
            value = value.squeeze(-1)
        else:
            raise NotImplementedError

        return value


    def forward(self, x, edge_index, edge_attr, node_type, t_vec=None,
                face_attr=None, face_edge_index=None, face_edge_attr=None, edge_is_valid=None):
        """
        : t_vec [N,1] is time on the nodes
        : y1 rearrange
        : y2 invagination
        : y3 division
        """
        x         = self.in_mlp_node(x, add_in_norm = False)
        edge_attr = self.in_mlp_edge(edge_attr, add_in_norm = False)
        if face_attr is not None:
            face_attr = self.in_mlp_face(face_attr, add_in_norm=False)
        if face_edge_attr is not None:
            face_edge_attr = self.in_mlp_face_edge(face_edge_attr, add_in_norm=False)

        # inject node type info
        if self.node_type_mode == "use":
            emb = self.embedding(node_type.squeeze(1))  # squeeze because our embedding should take (N,) and our default node_type is (N,1)
            x = x + emb

        # shared encoder
        z = F.relu(self.in_norm(self.encoder(x, edge_index, edge_attr, face_attr, face_edge_index,
                                             face_edge_attr, edge_is_valid=edge_is_valid, t_vec=t_vec)))

        # output head
        message_edge_index, message_edge_attr = select_valid_edges(edge_index, edge_attr, edge_is_valid)
        z1 = F.relu(self.out_head1(z, message_edge_index, message_edge_attr))
        y2 = F.relu(self.out_head2(z, message_edge_index, message_edge_attr))
        y3 = F.relu(self.out_head3(z, message_edge_index, message_edge_attr))

        y1 = self.decode(z1, edge_index)
        y2 = self.out_mlp2(y2)
        y3 = self.out_mlp3(y3)

        y1 = torch.sigmoid(y1)
        y2 = torch.sigmoid(y2)
        y3 = torch.sigmoid(y3)

        return y1, y2, y3, z


# --------------------------------------------
# 4. Model for rearrange-or-not and alignment
# --------------------------------------------
class MC_binary(torch.nn.Module):
    def __init__(self, in_channels, edge_dim, face_dim, face_edge_dim,
                 feature_num, hidden_channels,
                 layers, heads, dropout,
                 HO_hidden_channels=None,
                 node_type_mode = None,
                 time_emb_type = None,
                 time_emb_dim = None):
        super().__init__()

        HO_hidden_channels = hidden_channels if HO_hidden_channels is None else HO_hidden_channels
        self.node_type_mode = node_type_mode
        if node_type_mode == "use":
            self.embedding = nn.Embedding(7, feature_num)  # node types is torch.long range [0,1,2,3,4,5,6]

        self.in_mlp_node = MLP(in_channels, [feature_num, feature_num], out_channels=feature_num, dropout = 0.0)
        self.in_mlp_edge = MLP(edge_dim, [HO_hidden_channels, HO_hidden_channels], out_channels=HO_hidden_channels, dropout=0.0)
        self.in_mlp_face = MLP(face_dim, [HO_hidden_channels, HO_hidden_channels], out_channels=HO_hidden_channels, dropout=0.0)
        self.in_mlp_face_edge = MLP(face_edge_dim, [HO_hidden_channels, HO_hidden_channels], out_channels=HO_hidden_channels, dropout=0.0)

        if time_emb_type == "concat":
            encoder_in_ch = feature_num + 1
        else:
            encoder_in_ch = feature_num

        self.encoder = HigherOrderGT(in_channels=encoder_in_ch, hidden_channels=hidden_channels,
                                     num_layers=layers, heads=heads,
                                     dropout=dropout, edge_dim=HO_hidden_channels,
                                     time_emb_type=time_emb_type, time_emb_dim=time_emb_dim)

        # for rearrangement task
        self.in_norm = nn.LayerNorm(heads * hidden_channels)
        self.out_mlp = MLP(heads * hidden_channels, [hidden_channels, hidden_channels // 2], 1, dropout = 0.0)

        # for alignment task
        self.bulk_lin = nn.Linear(heads * hidden_channels, 1)

    def encode(self, x, edge_index, edge_attr, node_type, t_vec=None,
               face_attr=None, face_edge_index=None, face_edge_attr=None, edge_is_valid=None):
        x = self.in_mlp_node(x, add_in_norm = False)

        if self.node_type_mode == "use":
            emb = self.embedding(node_type.squeeze(1))  # squeeze because our embedding should take (N,) and our default node_type is (N,1)
            x = x + emb

        edge_attr = self.in_mlp_edge(edge_attr, add_in_norm = False)
        if face_attr is not None:
            face_attr = self.in_mlp_face(face_attr, add_in_norm=False)
        if face_edge_attr is not None:
            face_edge_attr = self.in_mlp_face_edge(face_edge_attr, add_in_norm=False)
        z = self.encoder(x, edge_index, edge_attr, face_attr, face_edge_index,
                         face_edge_attr, edge_is_valid=edge_is_valid, t_vec=t_vec)
        return z

    def decode(self, z, edge_index_sub, agg_type = "mlp"):
        z = F.relu(self.in_norm(z))
        # from hidden node to edge
        if agg_type == "sum":
            value = (z[edge_index_sub[0]] * z[edge_index_sub[1]]).sum(dim=1)
        elif agg_type == "mlp":
            value = (z[edge_index_sub[0]] * z[edge_index_sub[1]])
            value = self.out_mlp(value)
            value = value.squeeze(-1)
        else:
            raise NotImplementedError
        return torch.sigmoid(value)

    # scalar prediction
    def scalarPred(self, z, batch):
        z = F.relu(z)
        out = global_mean_pool(z, batch)
        out = self.bulk_lin(out)
        return out, z

    def recon_loss(self, z, pos_edge_index, neg_edge_index):
        EPS = 1e-10
        pos_loss = -torch.log(self.decode(z, pos_edge_index) + EPS).mean()
        neg_loss = -torch.log(1 - self.decode(z, neg_edge_index) + EPS).mean()
        return pos_loss + neg_loss

    def test(self, z, pos_edge_index, neg_edge_index):
        pos_y = z.new_ones(pos_edge_index.size(1))
        neg_y = z.new_zeros(neg_edge_index.size(1))
        y = torch.cat([pos_y, neg_y], dim=0)

        pos_pred = self.decode(z, pos_edge_index)
        neg_pred = self.decode(z, neg_edge_index)
        pred = torch.cat([pos_pred, neg_pred], dim=0)

        y, pred = y.detach().cpu().numpy(), pred.detach().cpu().numpy()

        return roc_auc_score(y, pred)

    def test_per_node_type(self, z, pos_edge_index, neg_edge_index, node_type):
        results = {}

        # to make sure node_type is [N,]
        node_type = node_type.squeeze(1) if node_type.dim() == 2 else node_type
        assert node_type.dim() == 1

        for type_id in range(node_type.max().item() + 1):  # assuming types 0 through 6
            # Mask edges where at least one node is of the given type
            pos_mask = (node_type[pos_edge_index[0]] == type_id) | (node_type[pos_edge_index[1]] == type_id)
            neg_mask = (node_type[neg_edge_index[0]] == type_id) | (node_type[neg_edge_index[1]] == type_id)

            pos_edges_filtered = pos_edge_index[:, pos_mask]
            neg_edges_filtered = neg_edge_index[:, neg_mask]

            num_pos = pos_edges_filtered.size(1)
            num_neg = neg_edges_filtered.size(1)

            if num_pos == 0 or num_neg == 0:
                results[type_id] = {
                    "auc": None,
                    "ap": None,
                    "num_pos_edges": num_pos,
                    "num_neg_edges": num_neg,
                }
                print(f"Type {type_id}: Insufficient data (pos: {num_pos}, neg: {num_neg})")
                continue

            # Labels
            pos_y = z.new_ones(num_pos)
            neg_y = z.new_zeros(num_neg)
            y = torch.cat([pos_y, neg_y], dim=0)

            # Predictions
            pos_pred = self.decode(z, pos_edges_filtered)
            neg_pred = self.decode(z, neg_edges_filtered)
            pred = torch.cat([pos_pred, neg_pred], dim=0)

            # Evaluation
            y_np = y.detach().cpu().numpy()
            pred_np = pred.detach().cpu().numpy()

            auc = roc_auc_score(y_np, pred_np)

            results[f"domain_{type_id}"] = {
                "auc": auc,
                "num_pos_edges": num_pos,
                "num_neg_edges": num_neg,
            }

        return results



