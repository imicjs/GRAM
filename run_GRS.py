import os
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored


# 循环计算，生成csv


# 配置
# datasets = ["blca", "brca", "gbmlgg", "luad", "ucec"]
datasets = ["ucec"]

folds = [0, 1, 2, 3, 4]

# K_list = [10, 20, 50]
# K_list = [100]
# K_list = [1, 2, 5]
# K_list = [10]
# K_list = [1, 2, 5, 10, 20, 50, 100]
K_list = [20]

# beta_list = [1]
# beta_list = [1, 5, 10, 20]
# beta_list = [0.01, 0.1, 0.5]
# beta_list = [0.01, 0.1, 0.5, 1, 5, 10, 20]
beta_list = [10]

# alpha_list = [0.0]
# alpha_list = [0.5]
# alpha_list = [0.1, 0.2, 0.5]
# alpha_list = [1.0, 2.0, 5.0]
alpha_list = [10.0,20.0]
# alpha_list = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0]

num_classes = 4

base_path = "/media/user/data/GRAM/results/5foldcv/MCAT_nll_surv_a0.0_5foldcv_gc32_concat"


# 核心函数-->计算单次 c-index
def compute_cindex(train_path, test_path, K, beta, alpha, dataset_name):

    train_data = torch.load(train_path)
    test_data = torch.load(test_path)

    train_features = train_data['h_omic_bag'].squeeze()
    train_labels   = train_data["labels"]

    test_features = test_data['h_omic_bag'].squeeze()
    test_labels   = test_data["labels"]

    # # 26.04.08
    # print("===== DEBUG DATA =====")
    # print("train_features shape:", train_features.shape)
    # print("train_features sum:", train_features.sum().item())
    #
    # print("test_features shape:", test_features.shape)
    # print("test_features sum:", test_features.sum().item())
    #
    # print("S_pred sum:", test_data['S_pred'].sum().item())
    # #

    event_times = test_data["event_times"]
    censorships = test_data["censorships"]

    # 1.归一化
    train_features = train_features / train_features.norm(dim=1, keepdim=True)
    test_features  = test_features  / test_features.norm(dim=1, keepdim=True)

    # 2.降维
    # train_features = train_features.mean(dim=1)
    # test_features  = test_features.mean(dim=1)
    # 26.04.21 改
    # 加权平均融合，而不是简单平均
    # attention
    attn_train = torch.softmax(train_features.mean(dim=-1), dim=1)
    train_features = train_features * attn_train.unsqueeze(-1)
    attn_test = torch.softmax(test_features.mean(dim=-1), dim=1)
    test_features = test_features * attn_test.unsqueeze(-1)
    # #

    # 3.one-hot
    train_onehot = F.one_hot(train_labels, num_classes).float()

    cache_keys = train_features
    cache_values = train_onehot


    # 4.相似度
    # 直接mean用该式子
    # affinity = test_features @ cache_keys.T

    # 26.04.15 改(不要降维bag)
    # test: [N_test, 6, 256]
    # train: [N_train, 6, 256]
    # 扩展维度
    # test_expand = test_features.unsqueeze(1)  # [N_test, 1, 6, 256]
    # train_expand = cache_keys.unsqueeze(0)  # [1, N_train, 6, 256]
    # # token-level 相似度
    # sim = (test_expand * train_expand).sum(dim=-1)  # [N_test, N_train, 6]
    # # 聚合 token
    # affinity = sim.mean(dim=-1)  # [N_test, N_train]

    # 26.04.21（加权平均时使用）
    affinity = torch.einsum('nmd,kmd->nmk', test_features, train_features)
    affinity = affinity.mean(dim=1)



    # 5.Top-K
    topk_values, topk_indices = affinity.topk(K, dim=1)
    # # 26.04.08
    # print("topk_indices sample:", topk_indices[0][:10])
    # #

    retrieved_labels = cache_values[topk_indices]

    # 6.权重
    # weights = torch.exp(beta * topk_values)
    # weights = weights / weights.sum(dim=1, keepdim=True)
    weights = torch.softmax(beta * topk_values, dim=1)

    # 7.Tip-Adapter 输出
    tip_logits = (weights.unsqueeze(-1) * retrieved_labels).sum(dim=1)
    tip_logits = torch.nan_to_num(tip_logits, nan=0.0)

    # # 26.04.08
    # print("tip_logits mean:", tip_logits.mean().item())
    # print("tip_logits std:", tip_logits.std().item())
    # #

    # 8.加权

    # 26.04.08
    # previous map is as follows:
    # logits = self.classifier(h).unsqueeze(0)
    # Y_hat = torch.topk(logits, 1, dim=1)[1]
    # hazards = torch.sigmoid(logits)
    # S = torch.cumprod(1 - hazards, dim=1)

    # logit = inverse_sigmoid(test_data['hazards'] )
    logits = torch.logit(torch.clamp(test_data['hazards_pred'], 1e-6, 1 - 1e-6))
    logit_sum = logits + alpha * tip_logits
    hazards_new = torch.sigmoid(logit_sum)
    S_new = torch.cumprod(1 - hazards_new, dim=1)
    pred = S_new

    # pred = test_data['Y_hat_pred'] + alpha * tip_logits

    # # 26.04.08
    # print("pred mean:", pred.mean().item())
    # #

    # 9.risk计算
    risk = -torch.sum(pred,dim=1)
    risk_np = risk.detach().cpu().numpy()

    # 10.c-index
    event_times_np = event_times.numpy()
    censorships_np = censorships.cpu().numpy()

    c_index = concordance_index_censored(
        (1 - np.array(censorships_np)).astype(bool),
        np.array(event_times_np),
        np.array(risk_np),
        tied_tol=1e-08
    )[0]
    return c_index


# 主循环
for dataset in datasets:

    print(f"\n===== Processing {dataset} =====")

    # 行索引（参数组合）
    row_names = []
    results = []

    for K in K_list:
        for beta in beta_list:
             for alpha in alpha_list:

                row_name = f"K{K}_b{beta}_a{alpha}"
                row_names.append(row_name)

                fold_results = []

                for fold in folds:

                    train_path = os.path.join(
                        base_path,
                        f"tcga_{dataset}_MCAT_nll_surv_a0.0_5foldcv_gc32_concat_s1",
                        f"fold_{fold}_train_embeddings.pt"
                    )

                    test_path = os.path.join(
                        base_path,
                        f"tcga_{dataset}_MCAT_nll_surv_a0.0_5foldcv_gc32_concat_s1",
                        f"fold_{fold}_val_embeddings.pt"
                    )

                    cindex = compute_cindex(
                        train_path, test_path,
                        K, beta, alpha,
                        dataset
                    )

                    fold_results.append(cindex)

                    print(f"{dataset} | fold{fold} | {row_name} -> {cindex:.8f}")

                results.append(fold_results)

    # 转 DataFrame
    df = pd.DataFrame(
        results,
        index=row_names,
        columns=[f"fold{i}" for i in folds]
    )

    # 保存文件
    #26.04.03
    # save_path = f"./{dataset}_cindex_results.csv"
    # df.to_csv(save_path)
    #改成追加行（用新的参数值去跑）
    # save_path = f"./{dataset}_cindex_results.csv"
    # 26.04.15
    save_path = f"./{dataset}_attn_cindex_results.csv"


    if os.path.exists(save_path):
        old_df = pd.read_csv(save_path, index_col=0)
        # df = pd.concat([old_df, df])  # 纵向拼接（追加行）
        df = pd.concat([old_df, df])
        df = df[~df.index.duplicated(keep='last')]

    df.to_csv(save_path)

    print(f"Saved: {save_path}")