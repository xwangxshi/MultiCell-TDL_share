import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy.stats
import scipy.io
import re
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

RUN_SCRIPTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'run', 'scripts'))
if RUN_SCRIPTS_DIR not in sys.path:
    sys.path.append(RUN_SCRIPTS_DIR)
from MC_data import MulticellData

print(os.getcwd())

#---------------------
#        Utils
#---------------------

def Custom_dataset(filepath0, embryo_name):
    matdata = scipy.io.loadmat(filepath0)
    x = torch.tensor(matdata['node_feature'], dtype=torch.float)
    node_pos = torch.tensor(matdata['node_pos'], dtype=torch.float)
    node_type = torch.tensor(matdata['node_type'], dtype=torch.long)

    # Time
    t = torch.tensor(matdata['t'], dtype=torch.float)
    VFF_frame = torch.tensor(matdata['VFF_frame'], dtype=torch.float)
    key_event_frame = torch.tensor(matdata['key_event_frame'], dtype=torch.float)
    frame_rate = torch.tensor(matdata['frame_rate'], dtype=torch.float)
    lag = torch.tensor(matdata['lag'], dtype=torch.float)

    # Convert the edge list to a numpy array (optional)
    edge_list = np.array(list(matdata['edge'])) - 1  # index start from 0 in python, from 1 in matlab
    edge_list = edge_list.astype(np.int16)
    edge_list = np.transpose(edge_list)
    edge_index = torch.tensor(edge_list, dtype=torch.long)

    # edge to lose
    edge_lose = np.array(list(matdata['lost_pairs'])) - 1
    edge_lose = edge_lose.astype(np.int16)
    edge_lose = np.transpose(edge_lose)
    edge_lose_index = torch.tensor(edge_lose, dtype=torch.long)

    # edge attr
    edge_attr = torch.tensor(matdata['edge_attr'], dtype=torch.float)
    edge_is_valid = edge_attr[:, 0] > 0

    # dual-face / triple-junction features
    cell_face_np = np.array(matdata['cell_face_lst'], dtype=np.int64)
    if cell_face_np.size == 0:
        cell_face_lst = torch.empty((0, 3), dtype=torch.long)
    else:
        cell_face_lst = torch.tensor(cell_face_np, dtype=torch.long) - 1

    cell_face_feature_np = np.array(matdata['cell_face_feature_lst'], dtype=np.float32)
    if cell_face_feature_np.size == 0:
        face_attr = torch.empty((0, 4), dtype=torch.float)
    else:
        face_attr = torch.tensor(cell_face_feature_np, dtype=torch.float)

    # PyG automatically offsets `face` when batching because it is a node-index tensor.
    face = cell_face_lst.t().contiguous()

    # face-edge incidence: row 0 is face id, row 1 is edge id.
    cell_face_edge_np = np.array(matdata['cell_face_edge_lst'], dtype=np.int64)
    if cell_face_edge_np.size == 0:
        face_edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        cell_face_edge_lst = torch.tensor(cell_face_edge_np, dtype=torch.long) - 1
        face_edge_index = cell_face_edge_lst.t().contiguous()

    cell_face_edge_feature_np = np.array(matdata['cell_face_edge_feature_lst'], dtype=np.float32)
    if cell_face_edge_feature_np.size == 0:
        face_edge_attr = torch.empty((0, 2), dtype=torch.float)
    else:
        face_edge_attr = torch.tensor(cell_face_edge_feature_np, dtype=torch.float)

    previous_face_feature_np = np.array(
        matdata.get('cell_face_feature_lst_previous_topology', np.empty((0, 2))),
        dtype=np.float32,
    )
    if previous_face_feature_np.size == 0:
        previous_face_attr = torch.empty((0, 2), dtype=torch.float)
    else:
        previous_face_attr = torch.tensor(previous_face_feature_np, dtype=torch.float)

    previous_face_edge_np = np.array(
        matdata.get('cell_face_edge_lst_previous_topology', np.empty((0, 2))),
        dtype=np.int64,
    )
    if previous_face_edge_np.size == 0:
        previous_face_edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        previous_face_edge_lst = torch.tensor(previous_face_edge_np, dtype=torch.long) - 1
        previous_face_edge_index = previous_face_edge_lst.t().contiguous()

    previous_face_edge_feature_np = np.array(
        matdata.get('cell_face_edge_feature_lst_previous_topology', np.empty((0, 1))),
        dtype=np.float32,
    )
    if previous_face_edge_feature_np.size == 0:
        previous_face_edge_attr = torch.empty((0, 1), dtype=torch.float)
    else:
        previous_face_edge_attr = torch.tensor(previous_face_edge_feature_np, dtype=torch.float)

    assert face_attr.size(0) == face.size(1)
    assert face_edge_attr.size(0) == face_edge_index.size(1)
    if face_edge_index.numel() > 0:
        assert int(face_edge_index[0].max()) < face.size(1)
        assert int(face_edge_index[1].max()) < edge_index.size(1)
    assert previous_face_edge_attr.size(0) == previous_face_edge_index.size(1)
    if previous_face_edge_index.numel() > 0:
        assert int(previous_face_edge_index[0].max()) < previous_face_attr.size(0)
        assert int(previous_face_edge_index[1].max()) < edge_index.size(1)

    # edge label
    time_until_rearrange = torch.tensor(matdata['time_until_rearrange'], dtype=torch.float)

    # node label
    time_until_invagination = torch.tensor(matdata['time_until_invagination'], dtype=torch.float)
    time_until_division = torch.tensor(matdata['time_until_division'], dtype=torch.float)

    # collect data
    data = MulticellData(x=x, node_pos=node_pos, node_type=node_type,
                         time_until_invagination=time_until_invagination, time_until_division=time_until_division,
                         t=t, VFF_frame=VFF_frame, key_event_frame = key_event_frame,
                         frame_rate=frame_rate, lag=lag,
                         edge_index=edge_index, edge_attr=edge_attr,
                         edge_is_valid=edge_is_valid,
                         face=face, face_attr=face_attr,
                         face_edge_index=face_edge_index, face_edge_attr=face_edge_attr,
                         previous_face_attr=previous_face_attr,
                         previous_face_edge_index=previous_face_edge_index,
                         previous_face_edge_attr=previous_face_edge_attr,
                         time_until_rearrange=time_until_rearrange,
                         edge_lose_index=edge_lose_index,
                         embryo_name=embryo_name)

    return data


# Define a function to extract the frame number from a filename
def extract_frame_number(filename):
    frame_number_match = re.search(r'frame(\d+)', filename)
    return int(frame_number_match.group(1))


def MainGetData(directory):
    foldernames = []
    for foldername in os.listdir(directory):
        if not foldername.startswith('.'):
            print(foldername)
            foldernames.append(os.path.join(directory, foldername))

    video_list = []
    for foldername in foldernames:
        # first get all the filenames in a folder
        filenames = []
        for filename in os.listdir(foldername):
            if not filename.startswith('.'):
                filenames.append(os.path.join(foldername, filename))

        # Sort filenames based on frame id
        sorted_filenames = sorted(filenames, key=extract_frame_number)

        # now append the data according to the sorted files
        data_list = []
        for filename in sorted_filenames:
            print(filename)
            data = Custom_dataset(filename, foldername)
            data_list.append(data)

        video_list.append(data_list)

    return video_list


#---------------------
#        MAIN
#---------------------

# load data
data_list = MainGetData(directory = "../__temporary_data_files/myDrosophilaProcessed")

# save data
import pickle
def save_dataset(data_list, file_name):
    with open(file_name, 'wb') as f:
        pickle.dump(data_list, f)

saveFileName = "../run/MultiCell.pkl"
save_dataset(data_list, saveFileName)



# ------------------------
# some visualization code
# ------------------------

def visualizeDataGraph(data_list, ind_lst):
    for i in ind_lst:
        print(i)
        data = data_list[i]
        points = data.node_pos
        edge_attr = data.edge_attr[:, 0]

        # Figure
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')

        edge_lose_index_t = data.edge_lose_index.T
        for edge in edge_lose_index_t:
            ax.plot([points[edge[0], 0], points[edge[1], 0]],
                    [points[edge[0], 1], points[edge[1], 1]],
                    [points[edge[0], 2], points[edge[1], 2]],
                    color='r', alpha=1.0, linewidth=2)

        edge_index_t = data.edge_index.T
        edge_norm = Normalize(vmin=edge_attr.min(), vmax=edge_attr.max())
        cmap = plt.cm.viridis
        sm = ScalarMappable(norm=edge_norm, cmap=cmap)

        for edge, value in zip(edge_index_t, edge_attr):
            color = sm.to_rgba(value)
            ax.plot([points[edge[0], 0], points[edge[1], 0]],
                    [points[edge[0], 1], points[edge[1], 1]],
                    [points[edge[0], 2], points[edge[1], 2]],
                    color=color, alpha=0.5, linewidth=1)

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_aspect('equal', adjustable='box')
        ax.view_init(elev=0, azim=90)
        plt.show()


# print one sample
print(data_list[0][0])

# visualize and print data length
for data in data_list:
    visualizeDataGraph(data, [50])
    print(len(data))


# plot histogram
for ind in range(8):
    temp_lst = []
    for video in data_list:
        for data in video:
            temp_lst.extend(data.x[:,ind])

    plt.hist(np.array(temp_lst), bins=30, edgecolor='k', alpha=0.5, label=f'Input x channel {ind}')
    plt.legend()
    plt.show()

for ind in range(data_list[0][0].edge_attr.size(1)):
    temp_lst = []
    for video in data_list:
        for data in video:
            temp_lst.extend(data.edge_attr[:,ind])

    plt.hist(np.array(temp_lst), bins=30, edgecolor='k', alpha=0.5, label=f'Edge attr channel {ind}')
    plt.legend()
    plt.show()
