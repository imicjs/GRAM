import os
import torch
import numpy as np
import pandas as pd

from sksurv.metrics import concordance_index_censored


RESULTS_DIR = "/media/user/data/GRAM/results/5foldcv/MCAT_nll_surv_a0.0_5foldcv_gc32_concat/tcga_brca_MCAT_nll_surv_a0.0_5foldcv_gc32_concat_s1"

NUM_FOLDS = 5


results = []

for fold in range(NUM_FOLDS):

    pt_file = os.path.join(
        RESULTS_DIR,
        f"fold_{fold}_val_embeddings.pt"
    )

    if not os.path.exists(pt_file):
        print(f"缺失文件: {pt_file}")
        continue

    print(f"读取 Fold {fold}")

    data = torch.load(
        pt_file,
        map_location="cpu",
        weights_only=False
    )


    # 读取生存信息
    S = data["S_pred"]

    event_times = data["event_times"].numpy()

    censorships = data["censorships"].numpy()


    # 计算 risk
    risk_scores = (-torch.sum(S, dim=1)).numpy()


    # 计算 c-index
    c_index = concordance_index_censored(
        (1 - censorships).astype(bool),
        event_times,
        risk_scores,
        tied_tol=1e-08
    )[0]

    results.append(
        {
            "fold": fold,
            "val_cindex": c_index
        }
    )

    print(f"Fold {fold} c-index = {c_index}")

# 汇总
summary_df = pd.DataFrame(results)

mean_cindex = summary_df["val_cindex"].mean()

summary_df.loc[len(summary_df)] = {
    "fold": "mean",
    "val_cindex": mean_cindex
}

# 保存
output_file = os.path.join(
    RESULTS_DIR,
    "summary_latest_1.csv"
)

summary_df.to_csv(
    output_file,
    index=False
)

print("\n======================")
print(summary_df)
print("======================")

print(f"\n保存完成：{output_file}")