import torch
import torch.nn.functional as F

num_classes = 4

data = torch.load("/media/user/data/GRAM/results/5foldcv/MCAT_nll_surv_a0.0_5foldcv_gc32_concat/tcga_blca_MCAT_nll_surv_a0.0_5foldcv_gc32_concat_s1/fold_0_train_embeddings.pt")
train_labels = data["labels"]
train_labels_onehot = F.one_hot(train_labels, num_classes).float()
for i in range(5):
     print(train_labels_onehot[i])