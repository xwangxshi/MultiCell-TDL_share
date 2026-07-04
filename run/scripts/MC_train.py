"""
This file contains the train function
"""

import torch


def high_order_kwargs(data):
    return {
        "face_attr": data.face_attr.cuda(),
        "face_edge_index": data.face_edge_index.cuda(),
        "face_edge_attr": data.face_edge_attr.cuda(),
        "edge_is_valid": data.edge_is_valid.cuda() if hasattr(data, "edge_is_valid") else None,
    }

def train(model,
          loader,
          optimizer, scaler,
          grad_clip,
          criterion = None,
          task_type = None,
          regularization_loss_factor = 0.0
          ):

    model.train()
    for data in loader:

        # get the time vector
        t_vec = data.t_vec.cuda() if hasattr(data, 't_vec') else None
        ho_kwargs = high_order_kwargs(data)

        # clear gradients
        optimizer.zero_grad()

        # pick a loss
        if task_type == "loss_or_not":

            # choose whether to embed node type (cell domain info)
            z = model.encode(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                             data.node_type.cuda(), t_vec, **ho_kwargs) # embed node type

            # loss1
            loss1 = model.recon_loss(z, data.pos_edge_label_index.cuda(), data.neg_edge_label_index.cuda())

            # loss2 regularization
            pred = model.decode(z,data.edge_index.cuda())
            loss2 = (pred.mean() - data.pos_edge_label_index.size(1)/data.edge_index.size(1))**2.0

            # total loss
            loss = loss1 + regularization_loss_factor * loss2

        elif task_type == "time_until_events":
            # get prediction
            pred1, pred2, pred3, _ = model(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                                           data.node_type.cuda(), t_vec, **ho_kwargs)
            # get loss
            loss,_, _, _, _, _, _ = criterion(pred1, pred2.squeeze(-1), pred3.squeeze(-1),
                                                 data.time_until_rearrange.squeeze(-1).cuda(),
                                                 data.time_until_invagination.squeeze(-1).cuda(),
                                                 data.time_until_division.squeeze(-1).cuda())

        elif task_type == "alignment":
            # --- CAUTION: time should never be passed into the model for the alignment task! ----
            z = model.encode(data.x.cuda(), data.edge_index.cuda(), data.edge_attr.cuda(),
                             data.node_type.cuda(), **ho_kwargs)
            pred, _ = model.scalarPred(z, data.batch.cuda())
            loss = criterion(pred.squeeze(), data.time.squeeze().cuda())

        else:
            raise NotImplementedError

        # update
        scaler.scale(loss).backward()

        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        scaler.step(optimizer)
        scaler.update()

    return float(loss.detach())
