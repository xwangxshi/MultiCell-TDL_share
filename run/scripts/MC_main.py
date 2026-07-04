import numpy as np
import os
import torch
from torch_geometric.loader import DataLoader
from transformers.optimization import get_scheduler
import matplotlib.pyplot as plt
import argparse
import MC_utils as MC_utils
import MC_utils_viz as MC_viz
from MC_loss import MC_loss
from MC_train import train
from MC_test import test
from MC_dataprep import get_datalist

# plot font settings
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 14

# argument parser
parser = argparse.ArgumentParser()

# data params
parser.add_argument('--edge_attr_gamma', type=float, default=1.0)
parser.add_argument('--input_time_scale', type=float, default=None, help="Choose None or 60, when it's set to None, the time won't be added as an input feature.")
parser.add_argument('--trans_label_type', type=str, default="clip",help="Options: clip, exp")
parser.add_argument('--label_cutoff_time', type=float, default=10.0)
parser.add_argument('--test_idx_lst', type=int, nargs='+', default=[2],help="You can use e.g. --test_idx_lst 0 1 2 to assign multiple embryos to the test set")
parser.add_argument('--train_idx', type=int, default=None, help="for ALIGNMENT task ONLY")

# model params
parser.add_argument('--num_layers', type=int, default=6)
parser.add_argument('--hidden_channels', type=int, default=24)
parser.add_argument('--HO_hidden_channels', type=int, default=None,
                    help="Hidden dimension for higher-order edge/face/face-edge latents. Defaults to hidden_channels.")
parser.add_argument('--heads', type=int, default=4)
parser.add_argument('--dropout', type=float, default=0.5)
parser.add_argument('--node_type_mode', type=str, default=None, help="Options: use")
parser.add_argument('--time_emb_type', type=str, default=None, help="Options: sinusoidal, concat")
parser.add_argument('--time_emb_dim', type=int, default=None)

# training params
parser.add_argument('--RandSeedNumber', type=int, default=42)
parser.add_argument('--weighted_loss_factor', type=float, default=0.0)
parser.add_argument('--regularization_loss_factor', type=float, default=0.0)
parser.add_argument('--corr_loss_factor', type=float, default=0.0)
parser.add_argument('--batch_size', type=int, default=32)
parser.add_argument('--learning_rate', type=float, default=5e-4)
parser.add_argument('--weight_decay', type=float, default=1e-8)
parser.add_argument('--EpochNum', type=int, default=500)
parser.add_argument('--scheduler_name', type=str, default=None, help="Options: cosine")
parser.add_argument('--num_warmup_steps', type=int, default=10)
parser.add_argument('--grad_clip', type=float, default=1.0)

# types
parser.add_argument('--task_type', type=str, default="loss_or_not",
                    help="Options: loss_or_not, time_until_events, alignment")

args = parser.parse_args()


# dataset path
data_path = 'MultiCell.pkl'

# create a folder to save results
result_folder_path = MC_utils.create_result_folder(base_path = "results", folder_string = "MC", task_type = args.task_type)

"""
Initialize
"""
# set random seed
MC_utils.set_seed(args.RandSeedNumber)

# preprocess and load data
data_list_train, data_list_test = get_datalist(data_path = data_path, args = args)

# data loaders
# We load test set a single batch, for proper calculation of AUC and correlation over the full set
train_loader = DataLoader(data_list_train, batch_size = args.batch_size, shuffle = True, drop_last = True)
test_loader = DataLoader(data_list_test, batch_size = len(data_list_test), shuffle = False)
visualize_loader = DataLoader(data_list_test, batch_size = 1, shuffle = False)


for step, data in enumerate(test_loader):
    print(f'[Step {step + 1}]')
    print(data)


# visualize domain
MC_viz.visualize_domain(visualize_loader, [30], result_folder_path, elev=0, azim=30)

# get model
model = MC_utils.get_model(data_list = data_list_train, args = args)

# get loss
criterion = None
if args.task_type == "alignment":
    criterion = torch.nn.MSELoss()
elif args.task_type == "time_until_events":
    criterion = MC_loss(task_type = args.task_type, weighted_loss_factor=args.weighted_loss_factor, corr_loss_factor=args.corr_loss_factor)


"""
Training
"""
# optimizer and scaler
optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
scaler = torch.amp.GradScaler('cuda', enabled=True)

# lr scheduler
scheduler = None
if args.scheduler_name is not None:
    scheduler = get_scheduler(
        name=args.scheduler_name,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.EpochNum,
    )

# initialize
metric_dict = {}
metric_dict["train"] = {"loss": [], "auc": [], "corr_rearrange":[], "corr_invagination":[], "corr_division":[], "corr_align":[]}
metric_dict["test"]  = {"loss": [], "auc": [], "corr_rearrange":[], "corr_invagination":[], "corr_division":[], "corr_align":[]}

# train over epochs
for epoch in range(1, args.EpochNum+1):

    # --------- train the model ----------
    loss = train(model, train_loader, optimizer, scaler, grad_clip=args.grad_clip, criterion=criterion,
                 task_type=args.task_type,
                 regularization_loss_factor=args.regularization_loss_factor)

    # update lr scheduler
    if scheduler is not None:
        scheduler.step()

    # ---------- validation -----------
    with torch.no_grad():
        model.eval()

        (roc_auc_train, train_loss,
         train_corr1, train_corr2, train_corr3, train_corr_align,
         result_dict_train) = test(
            model, train_loader, criterion=criterion, task_type=args.task_type
        )

        (roc_auc_test, test_loss,
         test_corr1, test_corr2, test_corr3, test_corr_align,
         result_dict_test)  = test(
            model, test_loader, criterion=criterion, task_type=args.task_type
        )

        print(f"Epoch{epoch:03d}, (Loss) train: {train_loss:.4f}, test: {test_loss:.4f}, "
              f"(Test corr) Rea.: {test_corr1:.4f}, Inv.: {test_corr2:.4f}, Div.: {test_corr3:.4f}, Align: {test_corr_align:.4f}, "
              f"(Train corr) Rea.: {train_corr1:.4f}, Inv.: {train_corr2:.4f}, Div.: {train_corr3:.4f}, Align: {train_corr_align:.4f}, "
              f"(ROC AUC) train: {roc_auc_train:.4f}, test: {roc_auc_test:.4f}.")

        # metrics train
        metric_dict["train"]["loss"].append(train_loss)
        metric_dict["train"]["auc"].append(roc_auc_train)
        metric_dict["train"]["corr_rearrange"].append(train_corr1)
        metric_dict["train"]["corr_invagination"].append(train_corr2)
        metric_dict["train"]["corr_division"].append(train_corr3)
        metric_dict["train"]["corr_align"].append(train_corr_align)

        # metrics test
        metric_dict["test"]["loss"].append(test_loss)
        metric_dict["test"]["auc"].append(roc_auc_test)
        metric_dict["test"]["corr_rearrange"].append(test_corr1)
        metric_dict["test"]["corr_invagination"].append(test_corr2)
        metric_dict["test"]["corr_division"].append(test_corr3)
        metric_dict["test"]["corr_align"].append(test_corr_align)

        if epoch % 50 == 0:
            # plot 1: loss over epoch
            plt.figure(figsize=(10, 4))
            plt.subplot(121)
            plt.plot(metric_dict["train"]["loss"], label='Train')
            plt.plot(metric_dict["test"]["loss"], label='Test')
            plt.yscale('log')
            plt.legend()
            plt.xlabel('Epochs')
            plt.ylabel('Loss')
            plt.subplot(122)
            plt.plot(metric_dict["train"]["auc"], label='Train')
            plt.plot(metric_dict["test"]["auc"], label='Test')
            plt.legend()
            plt.xlabel('Epochs')
            plt.ylabel('ROC_AUC')
            plt.tight_layout()
            plt.savefig(os.path.join(result_folder_path, 'loss_curves.png'), dpi=300, bbox_inches='tight')
            plt.close()

            # --- Task specific visualizations ---
            if args.task_type == "loss_or_not":
                MC_viz.visualize_data_Delaunay(model, visualize_loader, [30, 40, 50, 60, 70, 80], result_folder_path)

            elif args.task_type == "time_until_events":
                # plot 2: correlations over epoch
                plt.figure(figsize=(15, 4))
                plt.subplot(131)
                plt.plot(metric_dict["train"]["corr_rearrange"], label='Train')
                plt.plot(metric_dict["test"]["corr_rearrange"], label='Test')
                plt.legend()
                plt.xlabel('Epochs')
                plt.ylabel('Corr_rearrange')
                plt.subplot(132)
                plt.plot(metric_dict["train"]["corr_invagination"], label='Train')
                plt.plot(metric_dict["test"]["corr_invagination"], label='Test')
                plt.legend()
                plt.xlabel('Epochs')
                plt.ylabel('Corr_invagination')
                plt.subplot(133)
                plt.plot(metric_dict["train"]["corr_division"], label='Train')
                plt.plot(metric_dict["test"]["corr_division"], label='Test')
                plt.legend()
                plt.xlabel('Epochs')
                plt.ylabel('Corr_division')
                plt.tight_layout()
                plt.savefig(os.path.join(result_folder_path,'correlation_curves.png'), dpi=300, bbox_inches='tight')
                plt.close()

                # plot 3: pred vs truth (scatter down-sampled)
                MC_viz.plot_pred_vs_truth(pred=result_dict_test["time_until_rearrange"]["pred"],
                                          truth=result_dict_test["time_until_rearrange"]["truth"],
                                          pred_type="rearrange",
                                          label_cutoff_time = args.label_cutoff_time,
                                          result_folder_path = result_folder_path)

                MC_viz.plot_pred_vs_truth(pred=result_dict_test["time_until_invagination"]["pred"],
                                          truth=result_dict_test["time_until_invagination"]["truth"],
                                          pred_type="invagination",
                                          label_cutoff_time=args.label_cutoff_time,
                                          result_folder_path=result_folder_path)

                MC_viz.plot_pred_vs_truth(pred=result_dict_test["time_until_division"]["pred"],
                                          truth=result_dict_test["time_until_division"]["truth"],
                                          pred_type="division",
                                          label_cutoff_time=args.label_cutoff_time,
                                          result_folder_path=result_folder_path)

                # plot: clustering
                MC_viz.umap_time_until_events(model, visualize_loader, result_folder_path, ind_lst=[0,20,40,60,80])

            elif args.task_type == "alignment":
                plt.figure(figsize=(15, 4))
                plt.subplot(131)
                plt.plot(metric_dict["train"]["corr_align"], label='Train')
                plt.plot(metric_dict["test"]["corr_align"], label='Test')
                plt.xlabel('Epochs')
                plt.ylabel('Corr_alignment')
                plt.legend()

                plt.subplot(132)
                plt.scatter(np.array(result_dict_train["alignment"]["truth"]),
                            np.array(result_dict_train["alignment"]["pred"]),
                            s=5, c='k', alpha=0.5, label='data')
                xref = np.linspace(np.min(np.array(result_dict_train["alignment"]["truth"])),
                                   np.max(np.array(result_dict_train["alignment"]["truth"])), num=100)
                plt.plot(xref, xref, c='r', label='reference')
                plt.xlabel('Truth')
                plt.ylabel('Prediction')
                plt.legend()
                plt.title('Train')

                plt.subplot(133)
                plt.scatter(np.array(result_dict_test["alignment"]["truth"]),
                            np.array(result_dict_test["alignment"]["pred"]),
                            s=5, c='k', alpha=0.5, label='data')
                plt.xlabel('Truth')
                plt.ylabel('Prediction')
                plt.legend()
                plt.title('Test')
                plt.tight_layout()
                plt.savefig(os.path.join(result_folder_path, 'alignment_time.png'), dpi=300, bbox_inches='tight')
                plt.close()

                # activation
                MC_viz.visualize_data_activation(model, visualize_loader, [10, 20, 30, 40, 50],
                                                 result_folder_path, elev=0, azim=30)



# -----------------------------
#        save results
# -----------------------------
# args (replace None by [] for properly saving in matlab format)
args_dict = vars(args)
for key, value in args_dict.items():
    if value is None:
        args_dict[key] = []

data_to_save = {'params': args_dict, 'metrics': metric_dict, 'train_results': result_dict_train, 'test_results': result_dict_test}
MC_utils.save_results(result_folder_path=result_folder_path, args=args, data_to_save=data_to_save)

# save activation map for the alignment task
if args.task_type == "alignment":
    MC_utils.save_activation_map_per_frame(model=model, visualize_loader=visualize_loader, result_folder_path=result_folder_path, args=args)

# Save the model
torch.save(model.state_dict(), os.path.join(result_folder_path, 'MC_model_weights.pth'))
