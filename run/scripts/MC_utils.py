"""
This file contains various helper functions
"""

import os
from scipy import io
import numpy as np
import torch
from MC_data import MulticellData

# ---------------------
#       get model
# ---------------------
from MC_model import MC2, MC_binary
def get_model(data_list, args):

    # get some dimensions from the data_list
    in_channels = data_list[0].x.shape[1]
    edge_dim = data_list[0].edge_attr.shape[1]
    face_dim = data_list[0].face_attr.shape[1]
    face_edge_dim = data_list[0].face_edge_attr.shape[1]
    HO_hidden_channels_arg = getattr(args, 'HO_hidden_channels', None)
    HO_hidden_channels = HO_hidden_channels_arg if HO_hidden_channels_arg is not None else args.hidden_channels

    # get a model
    if args.task_type in ["rearrange_or_not", "loss_or_not"]:
        model = MC_binary(in_channels = in_channels, edge_dim = edge_dim,
                          face_dim = face_dim, face_edge_dim = face_edge_dim,
                          feature_num = args.hidden_channels, hidden_channels = args.hidden_channels,
                          HO_hidden_channels = HO_hidden_channels,
                          layers = args.num_layers, heads = args.heads, dropout = args.dropout,
                          node_type_mode = args.node_type_mode, time_emb_type = args.time_emb_type).cuda()

    elif args.task_type in ["time_until_events", "time_until_rearrange", "time_until_invagination", "time_until_division"]:
        model = MC2(in_channels = in_channels, edge_dim=edge_dim,
                    face_dim = face_dim, face_edge_dim = face_edge_dim,
                    feature_num = args.hidden_channels, hidden_channels = args.hidden_channels,
                    encoder_layers = args.num_layers, heads = args.heads, encoder_dropout = args.dropout,
                    HO_hidden_channels = HO_hidden_channels,
                    node_type_mode = args.node_type_mode,
                    time_emb_type = args.time_emb_type, time_emb_dim = args.time_emb_dim).cuda()

    elif args.task_type == "alignment":
        model = MC_binary(in_channels = in_channels, edge_dim = edge_dim,
                          face_dim = face_dim, face_edge_dim = face_edge_dim,
                          feature_num = args.hidden_channels, hidden_channels = args.hidden_channels,
                          HO_hidden_channels = HO_hidden_channels,
                          layers = args.num_layers, heads = args.heads, dropout = args.dropout,
                          node_type_mode = args.node_type_mode, time_emb_type = args.time_emb_type).cuda()

    else:
        raise ValueError("Invalid task type")

    # print the model out
    # print('\n')
    # print(model)
    # print('\n')

    return model


# ----------------------
#   set random seed
# ----------------------
import random
def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # making sure GPU runs are deterministic even if they are slower
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False # True
    print("Seeded everything: {}".format(seed))



# ------------------------
#   Data helper functions
# ------------------------

# load data
import pickle
def load_dataset(file_name):
    with open(file_name, 'rb') as f:
        data = pickle.load(f)
        return data


# train/test split
from copy import deepcopy
def train_test_split(video_list, test_idx_lst, train_idx):
    data_list_train = []
    data_list_test = []

    if train_idx is None:
        # Normally we use all the rest of videos as the train set
        for idx, video in enumerate(video_list):
            if idx in test_idx_lst:
                data_list_test.extend(deepcopy(video))
            else:
                data_list_train.extend(deepcopy(video))

    else:
        # In the alignment task, we will set ONE video as the train set
        for idx, video in enumerate(video_list):
            if idx in test_idx_lst:
                data_list_test.extend(deepcopy(video))
            if idx == train_idx:
                data_list_train.extend(deepcopy(video))

    return data_list_train, data_list_test


# directed -> undirected
def to_undirected(data_list):

    for data in data_list:

        # Original directed edges
        edge_index_directed = data.edge_index  # shape [2, N]
        edge_lose_index_directed = data.edge_lose_index
        edge_attr_directed = data.edge_attr  # shape [N, d]
        edge_is_valid_directed = data.edge_is_valid if hasattr(data, 'edge_is_valid') else edge_attr_directed[:, 0] > 0
        time_until_rearrange_directed = data.time_until_rearrange # shape [N,1]
        face_edge_index_directed = data.face_edge_index
        face_edge_attr_directed = data.face_edge_attr
        has_previous_topology = hasattr(data, 'previous_face_edge_index') and hasattr(data, 'previous_face_edge_attr')
        assert face_edge_attr_directed.size(0) == face_edge_index_directed.size(1)
        if face_edge_index_directed.numel() > 0:
            assert int(face_edge_index_directed[1].max()) < edge_index_directed.size(1)
        if has_previous_topology:
            previous_face_edge_index_directed = data.previous_face_edge_index
            previous_face_edge_attr_directed = data.previous_face_edge_attr
            assert previous_face_edge_attr_directed.size(0) == previous_face_edge_index_directed.size(1)
            if previous_face_edge_index_directed.numel() > 0:
                assert int(previous_face_edge_index_directed[1].max()) < edge_index_directed.size(1)

        # Flip direction of each edge, duplicate edge attributes for flipped edges
        edge_index_flipped = edge_index_directed[[1, 0], :]  # shape [2, N]
        edge_lose_index_flipped = edge_lose_index_directed[[1, 0], :] # shape [2, N]
        edge_attr_flipped = edge_attr_directed.clone()  # shape [N, d]
        edge_is_valid_flipped = edge_is_valid_directed.clone()
        time_until_rearrange_flipped = time_until_rearrange_directed.clone() # shape [N, 1]
        face_edge_index_flipped = face_edge_index_directed.clone()
        face_edge_index_flipped[1, :] += edge_index_directed.size(1)
        face_edge_attr_flipped = face_edge_attr_directed.clone()
        if has_previous_topology:
            previous_face_edge_index_flipped = previous_face_edge_index_directed.clone()
            previous_face_edge_index_flipped[1, :] += edge_index_directed.size(1)
            previous_face_edge_attr_flipped = previous_face_edge_attr_directed.clone()

        # Concatenate
        edge_index_undirected = torch.cat([edge_index_directed, edge_index_flipped], dim=1)  # [2, 2N]
        edge_lose_index_undirected = torch.cat([edge_lose_index_directed, edge_lose_index_flipped], dim=1)  # [2, 2N]
        edge_attr_undirected = torch.cat([edge_attr_directed, edge_attr_flipped], dim=0)  # [2N, d]
        edge_is_valid_undirected = torch.cat([edge_is_valid_directed, edge_is_valid_flipped], dim=0)
        time_until_rearrange_undirected = torch.cat([time_until_rearrange_directed, time_until_rearrange_flipped], dim=0)
        face_edge_index_undirected = torch.cat([face_edge_index_directed, face_edge_index_flipped], dim=1)
        face_edge_attr_undirected = torch.cat([face_edge_attr_directed, face_edge_attr_flipped], dim=0)
        if has_previous_topology:
            previous_face_edge_index_undirected = torch.cat([previous_face_edge_index_directed, previous_face_edge_index_flipped], dim=1)
            previous_face_edge_attr_undirected = torch.cat([previous_face_edge_attr_directed, previous_face_edge_attr_flipped], dim=0)

        # Overwrite
        data.edge_index = edge_index_undirected
        data.edge_lose_index = edge_lose_index_undirected
        data.edge_attr = edge_attr_undirected
        data.edge_is_valid = edge_is_valid_undirected
        data.time_until_rearrange = time_until_rearrange_undirected
        data.face_edge_index = face_edge_index_undirected
        data.face_edge_attr = face_edge_attr_undirected
        if has_previous_topology:
            data.previous_face_edge_index = previous_face_edge_index_undirected
            data.previous_face_edge_attr = previous_face_edge_attr_undirected

        # check duplicate
        edges = edge_index_undirected.t() # [2N, 2]
        unique_edges = torch.unique(edges, dim = 0)
        assert unique_edges.shape[0] == edges.shape[0], "Duplicate edges found in edge_index!"

    return data_list


# feature normalization
def feature_normalization(data_list, length_scale=10.0):
    """
    length_scale: default 10 microns
    """
    for data in data_list:
        # node
        x_temp = data.x
        x_temp[:, 0] = x_temp[:, 0] / length_scale ** 2 # area
        x_temp[:, 1] = x_temp[:, 1] / length_scale      # perimeter
        x_temp[:, 2] = x_temp[:, 2] * length_scale      # mean curvature
        x_temp[:, 3] = x_temp[:, 3] * length_scale      # root gaussian curvature
        x_temp[:, 4] = x_temp[:, 4] / length_scale ** 2 # area before
        x_temp[:, 5] = x_temp[:, 5] / length_scale      # perimeter before
        x_temp[:, 6] = x_temp[:, 6] * length_scale      # mean curvature before
        x_temp[:, 7] = x_temp[:, 7] * length_scale      # root gaussian curvature before

        # edge
        edge_attr_temp = data.edge_attr
        assert edge_attr_temp.size(1) == 2, "Expected edge_attr=[length_current, length_previous]. Regenerate MultiCell.pkl."
        if not hasattr(data, 'edge_is_valid'):
            data.edge_is_valid = edge_attr_temp[:, 0] > 0
        edge_attr_temp[:,  0] = edge_attr_temp[:,  0] / length_scale       # edge length
        edge_attr_temp[:,  1] = edge_attr_temp[:,  1] / length_scale       # edge length before

        # face
        assert hasattr(data, 'face_attr'), "Expected face_attr in regenerated MultiCell.pkl."
        face_attr_temp = data.face_attr
        assert face_attr_temp.size(1) == 4, "Expected face_attr=[vol, shear, vol_previous, shear_previous]."
        face_attr_temp[:, 0] = face_attr_temp[:, 0] / length_scale ** 2  # vol
        face_attr_temp[:, 2] = face_attr_temp[:, 2] / length_scale ** 2  # vol before
        data.face_attr = face_attr_temp

        assert hasattr(data, 'face_edge_attr'), "Expected face_edge_attr in regenerated MultiCell.pkl."
        assert data.face_edge_attr.size(1) == 2, "Expected face_edge_attr=[angle_current, angle_previous]."
        if hasattr(data, 'previous_face_attr'):
            assert data.previous_face_attr.size(1) == 2, "Expected previous_face_attr=[vol_previous, shear_previous]."
            data.previous_face_attr[:, 0] = data.previous_face_attr[:, 0] / length_scale ** 2
        if hasattr(data, 'previous_face_edge_attr'):
            assert data.previous_face_edge_attr.size(1) == 1, "Expected previous_face_edge_attr=[angle_previous]."

        # replace
        data.x = x_temp
        data.edge_attr = edge_attr_temp
    return data_list


# replace any nan with 0
def remove_any_nan(data_list):
    for data in data_list:
        # node
        nan_mask = torch.isnan(data.x)
        temp = data.x
        temp[nan_mask] = 0.0
        data.x = temp
        # edge
        nan_mask_edge = torch.isnan(data.edge_attr)
        temp_edge = data.edge_attr
        temp_edge[nan_mask_edge] = 0.0
        data.edge_attr = temp_edge
        # face
        nan_mask_face = torch.isnan(data.face_attr)
        temp_face = data.face_attr
        temp_face[nan_mask_face] = 0.0
        data.face_attr = temp_face
        # face-edge incidence
        nan_mask_face_edge = torch.isnan(data.face_edge_attr)
        temp_face_edge = data.face_edge_attr
        temp_face_edge[nan_mask_face_edge] = 0.0
        data.face_edge_attr = temp_face_edge
        # previous-frame topology used for old-style previous endpoint features
        if hasattr(data, 'previous_face_attr'):
            nan_mask_previous_face = torch.isnan(data.previous_face_attr)
            temp_previous_face = data.previous_face_attr
            temp_previous_face[nan_mask_previous_face] = 0.0
            data.previous_face_attr = temp_previous_face
        if hasattr(data, 'previous_face_edge_attr'):
            nan_mask_previous_face_edge = torch.isnan(data.previous_face_edge_attr)
            temp_previous_face_edge = data.previous_face_edge_attr
            temp_previous_face_edge[nan_mask_previous_face_edge] = 0.0
            data.previous_face_edge_attr = temp_previous_face_edge

    for data in data_list:
        if torch.isnan(data.edge_attr).any():
            raise ValueError
        if torch.isnan(data.face_attr).any():
            raise ValueError
        if torch.isnan(data.face_edge_attr).any():
            raise ValueError
        if hasattr(data, 'previous_face_attr') and torch.isnan(data.previous_face_attr).any():
            raise ValueError
        if hasattr(data, 'previous_face_edge_attr') and torch.isnan(data.previous_face_edge_attr).any():
            raise ValueError

    return data_list


# select negative edges
def SepEdge(data_list):

    # select negative edges
    data_list_temp = []
    for data in data_list:
        N_c2c = data.edge_index.size(1)
        data.pos_edge_label_index = data.edge_lose_index
        data.neg_edge_label_index = []
        if len(data.edge_lose_index.size())==2:
            edge_index_lose_set = {(data.edge_lose_index[0, i].item(), data.edge_lose_index[1, i].item()) for i in range(data.edge_lose_index.size(1))}

            # sample all negative edges
            sampled_edges = []
            for sampled_index in range(data.edge_index.size(1)):
                sampled_edge = (data.edge_index[0, sampled_index].item(), data.edge_index[1, sampled_index].item())
                if sampled_edge not in edge_index_lose_set:
                    sampled_edges.append(sampled_edge)

            # --- Below is an alternative option for training ---
            # sample the negative edges in the same amount as positive edges
            # while len(sampled_edges) < data.edge_lose_index.size(1):
            #     sampled_index  = torch.randint(0, N_c2c, (1,))
            #     sampled_edge = (data.edge_index[0, sampled_index].item(), data.edge_index[1, sampled_index].item())
            #     if sampled_edge not in edge_index_lose_set:
            #         sampled_edges.append(sampled_edge)

        data.neg_edge_label_index = torch.tensor(sampled_edges, dtype=torch.long).t()
        data_list_temp.append(data)

    return data_list_temp


# get labels corresponding to rearrange pairs on edges
def get_edge_labels(data_list):
    for data in data_list:
        edge_label = torch.zeros(data.edge_index.shape[1], dtype=torch.long)
        edge_tuples = {tuple(data.edge_index[:, i].tolist()): i for i in range(data.edge_index.shape[1])}
        pos_edge_loc = [edge_tuples[tuple(data.pos_edge_label_index[:, i].tolist())] for i in range(data.pos_edge_label_index.shape[1])]
        pos_edge_loc = torch.tensor(pos_edge_loc, dtype=torch.long)
        edge_label[pos_edge_loc] = 1.0
        data.edge_label = edge_label
    return data_list


# set input features
def set_input(data_list, task_type,
              edge_attr_gamma=1.0,
              input_time_scale = 60.0):
    for data in data_list:
        # exponential transform junction length
        assert data.edge_attr.size(1) == 2, "Expected edge_attr=[length_current, length_previous]. Regenerate MultiCell.pkl."
        assert hasattr(data, 'face_attr'), "Expected face_attr in regenerated MultiCell.pkl."
        assert data.face_attr.size(1) == 4, "Expected face_attr=[vol, shear, vol_previous, shear_previous]."
        assert hasattr(data, 'face_edge_attr'), "Expected face_edge_attr in regenerated MultiCell.pkl."
        assert data.face_edge_attr.size(1) == 2, "Expected face_edge_attr=[angle_current, angle_previous]."
        if edge_attr_gamma > 0.0:
            data.edge_attr[:, 0] = torch.exp(-edge_attr_gamma * data.edge_attr[:, 0]) # length
            data.edge_attr[:, 1] = torch.exp(-edge_attr_gamma * data.edge_attr[:, 1]) # length before

        # log transform shear since its range is broad
        epsilon = 1e-10 # safe log transform, avoid log zero
        data.face_attr[:, 1] = torch.log(data.face_attr[:, 1] + epsilon)
        data.face_attr[:, 3] = torch.log(data.face_attr[:, 3] + epsilon)

        # get lag time (min)
        assert data.frame_rate.numel() == 1 and data.lag.numel() == 1
        lag_time = data.frame_rate * data.lag

        # set input features
        if task_type in ["loss_or_not", "time_until_events"]:
            x_temp = torch.hstack(( data.x[:,0:4], (data.x[:,0:4] - data.x[:,4:8])/lag_time ))
            data.x = x_temp
            edge_attr_temp = torch.hstack(( data.edge_attr[:,0:1], (data.edge_attr[:,0:1] - data.edge_attr[:,1:2])/lag_time ))
            data.edge_attr = edge_attr_temp
        elif task_type == "alignment": # vertex info doesn't seem useful here
            x_temp = torch.hstack(( data.x[:,0:4], (data.x[:,0:4] - data.x[:,4:8])/lag_time ))
            data.x = x_temp
            edge_attr_temp = torch.hstack(( data.edge_attr[:,0:1], (data.edge_attr[:,0:1] - data.edge_attr[:,1:2])/lag_time ))
            data.edge_attr = edge_attr_temp
        else:
            raise ValueError

        face_attr_temp = torch.hstack((data.face_attr[:,0:2], (data.face_attr[:,0:2] - data.face_attr[:,2:4])/lag_time))
        data.face_attr = face_attr_temp
        face_edge_attr_temp = torch.hstack((data.face_edge_attr[:,0:1], (data.face_edge_attr[:,0:1] - data.face_edge_attr[:,1:2])/lag_time))
        data.face_edge_attr = face_edge_attr_temp

        # Optional: add time to the input
        if input_time_scale is not None:
            assert data.frame_rate.numel() == 1 and data.VFF_frame.numel() == 1 and data.t.numel() == 1
            time = (data.t - data.VFF_frame)* data.frame_rate
            time = time/input_time_scale
            time = torch.where(time < 0, torch.tensor(0.0), time)
            time_column = time.expand(data.x.size(0), 1)
            data.t_vec = time_column

    return data_list


# transform the label
# CAUTION: note that when preprocessing the data, we've set those cells without events to 0 by default.
# 1. exp_trans: take exp(-t/t0) as the label, and set those without events to 0
# 2. (DEFAULT) clip_trans: set those without event to t0, and clip max to t0
def trans_label(data_list, trans_label_type, y0):
    def exp_trans(y: torch.tensor, y0):
        y = torch.where(y != 0.0, torch.exp(-y / y0), y)
        return y
    def clip_trans(y: torch.tensor, y0):
        y = torch.where(y==0, y0, y)
        y = y/y0
        y = torch.clamp(y, max=1.0)
        return y

    for data in data_list:
        if trans_label_type == "exp":
            time_until_rearrange    = exp_trans(data.time_until_rearrange, y0)
            time_until_invagination = exp_trans(data.time_until_invagination, y0)
            time_until_division     = exp_trans(data.time_until_division, y0)
        elif trans_label_type == "clip":
            time_until_rearrange    = clip_trans(data.time_until_rearrange, y0)
            time_until_invagination = clip_trans(data.time_until_invagination, y0)
            time_until_division     = clip_trans(data.time_until_division, y0)
        else:
            raise NotImplementedError
        data.time_until_rearrange = time_until_rearrange
        data.time_until_invagination = time_until_invagination
        data.time_until_division = time_until_division

    return data_list


# Set the time unit to hour (it's frame id in the dataset)
def time_in_hours(data_list):
    for data in data_list:
        data.time = (data.t - 1.0) * data.frame_rate / 60.0 # in hours
        data.key_event_time = (data.key_event_frame - 1.0) * data.frame_rate / 60.0 # in hours
    return data_list


# create result folder
from datetime import datetime
def create_result_folder(base_path, folder_string, task_type):
    task_path = os.path.join(base_path, task_type)
    os.makedirs(task_path, exist_ok=True)
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    random_number = random.randint(1000, 9999)
    folder_name = f"{folder_string}_{current_time}_{random_number}"
    folder_path = os.path.join(task_path, folder_name)
    os.makedirs(folder_path, exist_ok=True)
    print('\n \n')
    print('---------------------------------------------------------')
    print(f"Result path: {folder_path}")
    print('---------------------------------------------------------')
    print('\n \n')
    return folder_path


# save results
def save_results(result_folder_path, args, data_to_save):
    HO_hidden_channels_arg = getattr(args, 'HO_hidden_channels', None)
    HO_hidden_channels = HO_hidden_channels_arg if HO_hidden_channels_arg is not None else args.hidden_channels
    file_name = (f'MC_layers{args.num_layers}_channels{args.hidden_channels}'
                f'_HOchannels{HO_hidden_channels}'
                f'_dropout{args.dropout}_heads{args.heads}_batchSize{args.batch_size}'
                f'_lr{args.learning_rate}_Epochs{args.EpochNum}_WeightDecay{args.weight_decay}_seed{args.RandSeedNumber}.mat')
    save_path = os.path.join(result_folder_path, file_name)
    io.savemat(save_path, data_to_save)
    print(save_path)


# save activation map per frame
@torch.no_grad()
def save_activation_map_per_frame(model, visualize_loader, result_folder_path, args):
    """
    make sure that the visualize loader used here contains
    one entry -> one frame
    """
    score_lst = []
    model.eval()
    weights = model.bulk_lin.weight
    for ind, data in enumerate(visualize_loader):
        z = model.encode(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(), data.node_type.cuda(),
                         face_attr=data.face_attr.cuda(),
                         face_edge_index=data.face_edge_index.cuda(),
                         face_edge_attr=data.face_edge_attr.cuda(),
                         edge_is_valid=data.edge_is_valid.cuda() if hasattr(data, 'edge_is_valid') else None)
        pred, activation = model.scalarPred(z,data.batch.cuda())
        pred = pred.detach().cpu().numpy()
        importance_scores = (weights*activation).sum(dim=-1).detach().cpu().numpy()
        time = data.time # time in hours
        t = data.t # raw frame id

        entry = {'scores': importance_scores.tolist(), 'node_type': data.node_type.tolist(),
                 'frame_id': t, 'time': time,'pred_time': pred,
                 'key_event_frame': data.key_event_frame.tolist(), 'frame_rate': data.frame_rate, 'lag': data.lag,
                 'embryo_name': data.embryo_name}
        score_lst.append(entry)

    # --------- save the activation score -------------------
    file_name = f'AM_train{args.train_idx}_test{args.test_idx_lst[0]}_Seed{args.RandSeedNumber}.mat'
    save_path = os.path.join(result_folder_path, file_name)
    io.savemat(save_path, {'data': score_lst})
