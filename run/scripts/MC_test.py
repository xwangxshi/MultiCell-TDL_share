"""
This file contains the test function
"""

import torch
import numpy as np
import scipy.stats


def high_order_kwargs(data):
    return {
        "face_attr": data.face_attr.cuda(),
        "face_edge_index": data.face_edge_index.cuda(),
        "face_edge_attr": data.face_edge_attr.cuda(),
        "edge_is_valid": data.edge_is_valid.cuda() if hasattr(data, "edge_is_valid") else None,
    }

@torch.no_grad()
def test(model, loader, criterion = None, task_type = None):
    """
    CAUTION: note that this function is written for a single-batch evaluation
    """

    model.eval()
    auc        = -1.0
    loss       = -1.0
    corr1      = -1.0
    corr2      = -1.0
    corr3      = -1.0
    corr_align = -1.0
    result_dict = {}

    for data in loader:

        # get the time vector
        t_vec = data.t_vec.cuda() if hasattr(data, 't_vec') else None
        ho_kwargs = high_order_kwargs(data)

        if task_type == "loss_or_not":
            # if len(result_dict.keys()) == 0:
            #     result_dict["loss_or_not"] = {"truth": [], "pred": []}
            z = model.encode(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                             data.node_type.cuda(), t_vec, **ho_kwargs)
            auc = model.test(z, data.pos_edge_label_index.cuda(), data.neg_edge_label_index.cuda())
            loss = model.recon_loss(z, data.pos_edge_label_index.cuda(), data.neg_edge_label_index.cuda()).detach().cpu()

            # calculate region-wise AUC
            domain_results = model.test_per_node_type(z, data.pos_edge_label_index.cuda(), data.neg_edge_label_index.cuda(), data.node_type.cuda())
            result_dict = domain_results

        elif task_type == "time_until_events":
            if len(result_dict.keys()) == 0:
                result_dict["time_until_rearrange"] = {"truth": [], "pred": []}
                result_dict["time_until_invagination"] = {"truth": [], "pred": []}
                result_dict["time_until_division"] = {"truth": [], "pred": []}

            # get prediction
            pred1, pred2, pred3, _ = model(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                                           data.node_type.cuda(), t_vec, **ho_kwargs)

            # get loss
            # get pred:y1, y2, y3, and labels t1, t2, t3 after filtering if any
            loss, y1, t1, y2, t2, y3, t3 = criterion(pred1, pred2.squeeze(-1), pred3.squeeze(-1),
                                             data.time_until_rearrange.squeeze(-1).cuda(),
                                             data.time_until_invagination.squeeze(-1).cuda(),
                                             data.time_until_division.squeeze(-1).cuda())
            loss = loss.detach().cpu()

            # calculate correlation
            # ONLY calculate correlation if there are more than 10 events
            num_threshold = 10.0
            if len(t1)>num_threshold:
                corr1, _ = scipy.stats.pearsonr(np.array(y1.detach().cpu()),             np.array(t1.detach().cpu()))
            if len(t2)>num_threshold:
                corr2, _ = scipy.stats.pearsonr(np.array(y2.squeeze(-1).detach().cpu()), np.array(t2.detach().cpu()))
            if len(t3)>num_threshold:
                corr3, _ = scipy.stats.pearsonr(np.array(y3.squeeze(-1).detach().cpu()), np.array(t3.detach().cpu()))

            # collect truth
            result_dict["time_until_rearrange"]["truth"].extend(t1.detach().cpu())
            result_dict["time_until_invagination"]["truth"].extend(t2.detach().cpu())
            result_dict["time_until_division"]["truth"].extend(t3.detach().cpu())
            # collect predict
            result_dict["time_until_rearrange"]["pred"].extend(y1.detach().cpu())
            result_dict["time_until_invagination"]["pred"].extend(y2.detach().cpu())
            result_dict["time_until_division"]["pred"].extend(y3.detach().cpu())

        elif task_type == "alignment":
            if len(result_dict.keys()) == 0:
                result_dict["alignment"] = {"truth": [], "pred": [], "key_event_time": []}
                result_dict["alignment"]["key_event_time"].append(data.key_event_time[0,:]) # we only need one since all should be the same

            # --- CAUTION: make sure time is never passed into the alignment task! ----
            z = model.encode(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                             data.node_type.cuda(), **ho_kwargs)
            pred, _ = model.scalarPred(z, data.batch.cuda())
            loss = criterion(pred.squeeze(), data.time.squeeze().cuda()).detach().cpu()

            # calculate correlation
            corr_align, _ = scipy.stats.pearsonr(np.array(pred.squeeze().detach().cpu()), np.array(data.time.squeeze().detach().cpu()))

            # collect truth and prediction
            result_dict["alignment"]["truth"].extend(data.time.squeeze())
            result_dict["alignment"]["pred"].extend(pred.squeeze().detach().cpu())


        # Note that test set is loaded in a single batch for evaluating full set AUC and correlations
        break

    return auc, loss, corr1, corr2, corr3, corr_align, result_dict
