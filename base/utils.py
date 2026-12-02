import sys
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F


class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass


def param_count(model):
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return num_params


def display_loss(loss, save_path=None):
    plt.plot(loss)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')

    if save_path:
        plt.savefig(save_path)
    else:
        plt.show()


def display_2data(data1, data2, title, lb,
                  name1="Data 1", name2="Data 2",
                  min_y=None, max_y=None, save_path=None):
    plt.figure()

    plt.plot(data1, label=name1)
    plt.plot(data2, label=name2)

    title_size = 18
    label_size = 16
    tick_size = 14
    legend_size = 14

    plt.xticks(fontsize=tick_size)
    plt.yticks(fontsize=tick_size)

    plt.title(title, fontsize=title_size)
    plt.xlabel("Epoch", fontsize=label_size)
    plt.ylabel(lb, fontsize=label_size)
    plt.legend(fontsize=legend_size)

    if max_y is not None:
        plt.ylim(bottom=0, top=max_y)

    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()
        plt.close()


#-------------------------------------------------------------
# Loss Calculation
#-------------------------------------------------------------

def ce_loss(feature1, feature2, tau=0.07, normalize=True):
    """InfoNCE-style contrastive alignment loss between two batches of same-index pairs

    feature1: Tensor of shape [N, D] (or [N, T, D], flattened internally)
    feature2: Tensor of shape [N, D] (or [N, T, D], flattened internally)
    tau: temperature (float)
    """
    if feature1.dim() == 3:
        feature1 = feature1.reshape(feature1.size(0), -1)
        feature2 = feature2.reshape(feature2.size(0), -1)

    # 1. Normalize
    if normalize:
        f1_norm = torch.sum(feature1 * feature1, dim=-1, keepdim=True).sqrt().clamp(min=1e-8)
        f2_norm = torch.sum(feature2 * feature2, dim=-1, keepdim=True).sqrt().clamp(min=1e-8)

        f1 = feature1 / f1_norm
        f2 = feature2 / f2_norm
    else:
        f1 = feature1
        f2 = feature2

    # 2. Similarity matrix (dot product = cosine)
    sim_matrix = torch.matmul(f1, f2.transpose(0, 1))
    logits = sim_matrix / tau

    # 3. Cross-entropy
    batch_size = logits.size(0)
    device = logits.device
    labels = torch.arange(batch_size, device=device)
    loss = F.cross_entropy(logits, labels)
    return loss


def vicreg_loss(feature, var_coeff=1.0, cov_coeff=10.0, normalize=False):
    # VICReg-style regularizer
    def variance_term(z):
        std = z.std(dim=0)  # [D] std over batch for each dimension
        penalty = F.relu(1.0 - std) # penalty if std < 1
        return penalty.mean()

    def covariance_term(z):
        z = z - z.mean(dim=0) # center
        cov = (z.T @ z) / (N - 1) # [D, D] covariance (without 1/(N-1) factor scale it's fine up to constant)
        diag = torch.diag(cov) # zero diagonal and square off-diagonal
        cov_no_diag = cov - torch.diag(diag)
        return (cov_no_diag ** 2).sum() / D

    if feature.dim() > 2:
        feature = feature.reshape(feature.size(0), -1)

    # L2 normalization
    if normalize:
        f_norm = feature.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        z = feature / f_norm
    else:
        z = feature
    N, D = z.shape

    var_loss = variance_term(z)     # Variance term: encourage std per dim >= 1
    cov_loss = covariance_term(z)   # Covariance term: decorrelate different feature dimensions
    loss = var_coeff * var_loss + cov_coeff * cov_loss
    return loss

