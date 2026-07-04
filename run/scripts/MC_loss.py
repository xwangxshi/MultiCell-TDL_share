"""
This file contains the loss functions
"""

import torch

# ------------------
#  Helper functions
# ------------------
def calc_correlation(y,t):
    # mean and std
    y_mean = torch.mean(y)
    t_mean = torch.mean(t)
    y_std = torch.std(y)
    t_std = torch.std(t)

    # Covariance
    cov = torch.mean((y - y_mean) * (t - t_mean))

    # Pearson correlation coefficient
    correlation = cov / (y_std * t_std + 1e-8)
    return correlation

def huber_loss(y, t):
    delta = 0.3
    error = y - t
    abs_error = torch.abs(error)
    quadratic_error = 0.5 * error ** 2
    linear_error = delta * (abs_error - 0.5 * delta)
    loss = torch.where(abs_error <= delta, quadratic_error, linear_error)
    return loss

def filter_label(pred, label):
    mask = label < 1.0
    pred = pred[mask]
    label = label[mask]
    return pred, label


# ------------------------------
#      the main loss function
# ------------------------------
class MC_loss(torch.nn.Module):
    def __init__(self, task_type="time_until_events",
                add_label_filter=False,
                weight_type="binary", loss_type="MAE",
                weighted_loss_factor=0.0, corr_loss_factor=0.0):
        super().__init__()

        self.task_type = task_type
        self.add_label_filter = add_label_filter
        self.weight_type = weight_type
        self.loss_type = loss_type
        self.weighted_loss_factor = weighted_loss_factor
        self.corr_loss_factor = corr_loss_factor

    def forward(self, y1, y2, y3, t1, t2, t3):
        """
        Custom loss function, always return filtered labels
        when specify add_label_filter=True, use filtered label to calculate loss
        """

        assert (len(y1.shape) == 1) and (len(t1.shape) == 1)
        assert (len(y2.shape) == 1) and (len(t2.shape) == 1)
        assert (len(y3.shape) == 1) and (len(t3.shape) == 1)

        # filtered label
        y1_filtered, t1_filtered = filter_label(y1, t1)
        y2_filtered, t2_filtered = filter_label(y2, t2)
        y3_filtered, t3_filtered = filter_label(y3, t3)

        # -------------------------------
        #  calculate loss
        # -------------------------------
        # filter label if specified
        if self.add_label_filter:
            y1, t1, y2, t2, y3, t3 = y1_filtered, t1_filtered, y2_filtered, t2_filtered, y3_filtered, t3_filtered

        # add loss weights if specified
        if self.weight_type == "exponential":
            weight1 = torch.exp(-self.weighted_loss_factor * t1)
            weight2 = torch.exp(-self.weighted_loss_factor * t2)
            weight3 = torch.exp(-self.weighted_loss_factor * t3)
        elif self.weight_type == "polynomial":
            base_weight = 0.01
            weight1 = (1.0 - t1) ** self.weighted_loss_factor + base_weight
            weight2 = (1.0 - t2) ** self.weighted_loss_factor + base_weight
            weight3 = (1.0 - t3) ** self.weighted_loss_factor + base_weight
        elif self.weight_type == "binary":
            weight1 = torch.where(t1 == 1, torch.tensor(1.0 / self.weighted_loss_factor), torch.tensor(1.0))
            weight2 = torch.where(t2 == 1, torch.tensor(1.0 / self.weighted_loss_factor), torch.tensor(1.0))
            weight3 = torch.where(t3 == 1, torch.tensor(1.0 / self.weighted_loss_factor), torch.tensor(1.0))
        elif self.weight_type == "binary_exp":
            weight1 = torch.where(t1 == 1, torch.tensor(0.05), torch.exp(-self.weighted_loss_factor*t1) + 1.0)
            weight2 = torch.where(t2 == 1, torch.tensor(0.05), torch.exp(-self.weighted_loss_factor*t2) + 1.0)
            weight3 = torch.where(t3 == 1, torch.tensor(0.05), torch.exp(-self.weighted_loss_factor*t3) + 1.0)
        elif self.weight_type == "constant":
            weight1 = 1.0
            weight2 = 1.0
            weight3 = 1.0
        else:
            raise NotImplementedError

        # calculate loss
        if  self.loss_type == "MAE":
            loss1 = (weight1 * torch.abs(y1 - t1)).mean()
            loss2 = (weight2 * torch.abs(y2 - t2)).mean()
            loss3 = (weight3 * torch.abs(y3 - t3)).mean()

        elif self.loss_type == "MSE":
            loss1 = (weight1 * (y1 - t1) ** 2).mean()
            loss2 = (weight2 * (y2 - t2) ** 2).mean()
            loss3 = (weight3 * (y3 - t3) ** 2).mean()

        elif self.loss_type == "huber":
            loss1 = huber_loss(y1, t1).mean()
            loss2 = huber_loss(y2, t2).mean()
            loss3 = huber_loss(y3, t3).mean()
        else:
            raise NotImplementedError

        # calculate correlation losses if specified
        corr_loss1 = 0.0
        corr_loss2 = 0.0
        corr_loss3 = 0.0
        if self.corr_loss_factor > 0.0:
            corr_loss1 = self.corr_loss_factor * (1.0 - calc_correlation(y1_filtered, t1_filtered))
            corr_loss2 = self.corr_loss_factor * (1.0 - calc_correlation(y2_filtered, t2_filtered))
            corr_loss3 = self.corr_loss_factor * (1.0 - calc_correlation(y3_filtered, t3_filtered))

        # choose loss
        if self.task_type == "time_until_events":
            loss = loss1 + loss2 + loss3 + corr_loss1 + corr_loss2 + corr_loss3
        elif self.task_type == "time_until_rearrange":
            loss = loss1 + corr_loss1
        elif self.task_type == "time_until_invagination":
            loss = loss2 + corr_loss2
        elif self.task_type == "time_until_division":
            loss = loss3 + corr_loss3
        else:
            raise NotImplementedError

        return loss, y1_filtered, t1_filtered, y2_filtered, t2_filtered, y3_filtered, t3_filtered