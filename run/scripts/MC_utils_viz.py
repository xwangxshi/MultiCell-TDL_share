"""
This file contains various visualization functions
"""

import torch
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from scipy import io
import scipy.stats


def high_order_kwargs(data):
    return {
        "face_attr": data.face_attr.cuda(),
        "face_edge_index": data.face_edge_index.cuda(),
        "face_edge_attr": data.face_edge_attr.cuda(),
        "edge_is_valid": data.edge_is_valid.cuda() if hasattr(data, "edge_is_valid") else None,
    }


# --- plot prediction vs truth ---
def plot_pred_vs_truth(pred, truth, pred_type, label_cutoff_time, result_folder_path, skip_step_size=100):

    x = label_cutoff_time * np.array(truth[::skip_step_size]) # scale back to the dimensional time (minutes)
    y = label_cutoff_time * np.array(pred[::skip_step_size])  # scale back to the dimensional time (minutes)

    plt.figure(figsize=(3.5, 3))
    ax = sns.kdeplot(x=x, y=y, cmap="rocket_r", fill=True, levels=10, cbar=False, cut=12)
    plt.scatter(x, y, s=1, c='lightblue', alpha=0.1, label='Data')
    xref = np.linspace(0.0, label_cutoff_time, num=100)
    plt.plot(xref, xref, c='k', label='Reference', linewidth=1, linestyle='dashed')
    plt.xlim([0.0, label_cutoff_time])
    plt.ylim([0.0, label_cutoff_time])
    plt.xlabel('Truth (min)')
    plt.ylabel('Prediction (min)')
    plt.tight_layout()
    plt.savefig(os.path.join(result_folder_path, f'pred_vs_truth_{pred_type}.pdf'), dpi=300, bbox_inches='tight')
    plt.close()


# --- Plot junction loss prediction on the Delaunay graph ---
@torch.no_grad()
def visualize_data_Delaunay(model, loader, ind_lst, result_folder_path):
    model.eval()
    for ind, data in enumerate(loader):  # Iterate in batches over the training/test dataset.

        # get several attr that might or might not be None
        t_vec = data.t_vec.cuda() if hasattr(data, 't_vec') else None
        ho_kwargs = high_order_kwargs(data)

        if ind in ind_lst:
            z = model.encode(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                             data.node_type.cuda(), t_vec, **ho_kwargs)
            pred = model.decode(z,data.edge_index.cuda())
            pred = pred.detach().cpu()
            pred = pred.numpy()
            points = data.node_pos.detach().cpu()
            edge_index = data.edge_index.detach().cpu().T.view(-1,2)
            pos_index = data.pos_edge_label_index.T.view(-1,2)

            # plots
            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')

            # print(pred)
            for edge, pred_edge in zip(edge_index, pred):
                  if points[edge[0], 1] < 100.0:
                      plt.plot([points[edge[0], 2], points[edge[1], 2]],
                              [points[edge[0], 0], points[edge[1], 0]],
                              [points[edge[0], 1], points[edge[1], 1]],
                                c = plt.cm.viridis(pred_edge),linewidth=4)

            for edge in pos_index:
                  if points[edge[0], 1] < 100.0:
                        plt.plot([points[edge[0], 2], points[edge[1], 2]],
                                [points[edge[0], 0], points[edge[1], 0]],
                                [points[edge[0], 1], points[edge[1], 1]],
                                  'r', alpha=1.0, linewidth=1)

            ax.set_xlabel('Z')
            ax.set_ylabel('X')
            ax.set_zlabel('Y')
            ax.set_aspect('equal', adjustable='box')
            ax.view_init(elev=90, azim=90)
            plt.tight_layout()
            plt.savefig(os.path.join(result_folder_path, f'3D_frame{ind}.pdf'), dpi=300, bbox_inches='tight')
            plt.close()


# --- visualize the activation on cells for the alignment task ---
@torch.no_grad()
def visualize_data_activation(model, loader, ind_lst, result_folder_path, elev=30, azim=-60):
    model.eval()
    weights = model.bulk_lin.weight
    for ind, data in enumerate(loader):
        ho_kwargs = high_order_kwargs(data)
        if ind in ind_lst:
            z = model.encode(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                             data.node_type.cuda(), **ho_kwargs)
            _, activation = model.scalarPred(z,data.batch.cuda())
            importance_scores = (weights*activation).sum(dim=-1).detach().cpu()

            cmap = plt.cm.get_cmap('seismic')
            vmin, vmax = np.percentile(importance_scores.numpy(), [5, 95])
            norm = plt.Normalize(vmin=vmin, vmax=vmax)
            points = data.node_pos

            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')
            sc = ax.scatter(points[:,2], points[:,1], points[:,0], s=50, c=importance_scores, cmap=cmap, norm=norm, alpha=1.0)
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label("Activation")

            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_aspect('equal', adjustable='box')
            ax.view_init(elev=elev, azim=azim)
            plt.tight_layout()
            plt.savefig(os.path.join(result_folder_path, f'activation_frame{ind}_elev{elev}_azim{azim}.pdf'), dpi=100, bbox_inches='tight')
            plt.close()


# --- visualize tissue domains ---
@torch.no_grad()
def visualize_domain(loader, ind_lst, result_folder_path, elev=30, azim=-60):
    for ind, data in enumerate(loader):
        if ind in ind_lst:

            # set value to visualize
            val = data.node_type
            cmap = plt.cm.get_cmap('seismic')
            norm = plt.Normalize(vmin=min(val), vmax=max(val))
            points = data.node_pos

            fig = plt.figure(figsize=(10, 10))
            ax = fig.add_subplot(111, projection='3d')
            sc = ax.scatter(points[:,2], points[:,1], points[:,0], s=50, c=val, cmap=cmap, norm=norm, alpha=1.0)
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label("Activation")

            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_aspect('equal', adjustable='box')
            ax.view_init(elev=elev, azim=azim)
            plt.tight_layout()
            plt.savefig(os.path.join(result_folder_path, f'domainLabel_frame{ind}_elev{elev}_azim{azim}.pdf'), dpi=100, bbox_inches='tight')
            plt.close()


# ------------------
#       UMAP
# -----------------
import os
import torch
import matplotlib.pyplot as plt
from umap import UMAP

@torch.no_grad()
def umap_time_until_events(model, visualize_loader, result_folder_path, ind_lst):
    z_umap_lst = []
    model.eval()
    for ind, data in enumerate(visualize_loader):
        if ind in ind_lst:
            # Optional input
            t_vec = data.t_vec.cuda() if hasattr(data, 't_vec') else None
            ho_kwargs = high_order_kwargs(data)

            # Model inference
            _, _, _, z = model(data.x.cuda(), data.edge_index.cuda(),
                               data.edge_attr.cuda(), data.node_type.cuda(), t_vec, **ho_kwargs)

            # Convert to numpy
            z_np = z.detach().cpu().numpy()
            x_np = data.x.cpu().numpy()
            domain_np = data.node_type.squeeze(1).cpu().numpy()

            # UMAP projection
            umap = UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=42)
            z_umap = umap.fit_transform(z_np)

            # ------------------Plot: UMAP domains -------------------
            plt.figure(figsize=(8, 6))
            domain_names = ["NA", "CF", "VF", "PMG", "Dorsal", "GB", "Head"]
            for i in range(1, 7):  # domain labels 1 to 6
                idx = domain_np == i
                plt.scatter(z_umap[idx, 0], z_umap[idx, 1], label=domain_names[i], s=3, alpha=0.7)

            plt.title(f'frame{ind}')
            plt.xlabel("UMAP dim 1")
            plt.ylabel("UMAP dim 2")
            plt.legend(title="Domain", bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.axis('equal')
            plt.xlim(-10.0, 20.0)
            plt.ylim(-10.0, 20.0)
            # plt.axis('off')
            plt.tight_layout()
            plt.savefig(os.path.join(result_folder_path, f'umap_frame{ind}.pdf'), dpi=100, bbox_inches='tight')
            plt.close()

            # ---------------- Plot: z channels on UMAP ----------------
            num_z_channels = z_np.shape[1]
            ncols = 10
            nrows = int(np.ceil(num_z_channels / ncols))
            fig, axs = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.5 * nrows))
            axs = axs.flatten()

            for i in range(num_z_channels):
                sc = axs[i].scatter(z_umap[:, 0], z_umap[:, 1], c=z_np[:, i],
                                    cmap='plasma', s=1, alpha=0.7)
                axs[i].set_title(f'z[{i}]')
                axs[i].axis('equal')
                axs[i].axis('off')
                fig.colorbar(sc, ax=axs[i], fraction=0.046, pad=0.04)

            for j in range(num_z_channels, len(axs)):
                axs[j].axis('off')

            plt.tight_layout()
            plt.savefig(os.path.join(result_folder_path, f'umap_z_channels_frame{ind}.png'), dpi=200,
                        bbox_inches='tight')
            plt.close()

            # ---------------- Plot: x channels on UMAP ----------------
            num_x_channels = x_np.shape[1]
            ncols = 10
            nrows = int(np.ceil(num_x_channels / ncols))
            fig, axs = plt.subplots(nrows, ncols, figsize=(3.5 * ncols, 3.5 * nrows))
            axs = axs.flatten()

            for i in range(num_x_channels):
                sc = axs[i].scatter(z_umap[:, 0], z_umap[:, 1], c=x_np[:, i],
                                    cmap='plasma', s=1, alpha=0.7)
                axs[i].set_title(f'x[{i}]')
                axs[i].axis('equal')
                axs[i].axis('off')
                fig.colorbar(sc, ax=axs[i], fraction=0.046, pad=0.04)

            for j in range(num_x_channels, len(axs)):
                axs[j].axis('off')

            plt.tight_layout()
            plt.savefig(os.path.join(result_folder_path, f'umap_x_channels_frame{ind}.png'), dpi=200,
                        bbox_inches='tight')
            plt.close()



            # --------------- collect z_umap --------------------
            entry = {'z_umap': z_umap.tolist(),
                     'z': z_np.tolist(),
                     'domain': domain_np.tolist(),
                     'frame': ind}
            z_umap_lst.append(entry)

    # save umap to .mat
    save_path = os.path.join(result_folder_path, 'MC_umap.mat')
    io.savemat(save_path, {'data': z_umap_lst})
