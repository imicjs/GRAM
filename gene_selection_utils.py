import os
import numpy as np
import pandas as pd

from lifelines import CoxPHFitter
from tqdm import tqdm

# 1.原始CSV路径
INPUT_CSV = "/media/user/data/GRAM/dataset_csv/tcga_brca_all_clean.csv"

# 2.输出CSV路径
OUTPUT_CSV = "/media/user/data/GRAM/dataset_selected"

# 3.survival列名
SURVIVAL_COL = "survival_month"

# 4.event/censorship列名
EVENT_COL = "censorship"

# 5.样本ID列
ID_COL = "case_id"

# 6.保留多少gene
TOPK = 512

# 读取CSV
df = pd.read_csv(INPUT_CSV)

print("Original shape:", df.shape)

# survival信息
survival_time = df[SURVIVAL_COL]

# Cox要求:
# 1=death
# 0=censored
event = (df[EVENT_COL] == 0).astype(int)

# 非gene列
exclude_cols = [
    ID_COL,
    SURVIVAL_COL,
    EVENT_COL
]

# gene列
gene_cols = [
    c for c in df.columns
    if c not in exclude_cols
]

print("Num genes:", len(gene_cols))


# Cox筛选
p_values = []

for gene in tqdm(gene_cols):

    temp_df = pd.DataFrame({
        "gene": df[gene],
        "time": survival_time,
        "event": event
    })

    try:

        cph = CoxPHFitter()

        cph.fit(
            temp_df,
            duration_col="time",
            event_col="event"
        )

        p = cph.summary.loc["gene", "p"]

    except:

        p = 1.0

    p_values.append((gene, p))


# 排序
p_values = sorted(
    p_values,
    key=lambda x: x[1]
)

# Top-K
selected_genes = [
    x[0]
    for x in p_values[:TOPK]
]

print("\nSelected genes:")

print(selected_genes[:20])


# 生成新CSV
new_df = df[
    exclude_cols + selected_genes
]

print("\nSelected shape:")

print(new_df.shape)


# 保存
new_df.to_csv(
    OUTPUT_CSV,
    index=False
)


# 保存gene列表
gene_df = pd.DataFrame({
    "selected_gene": selected_genes
})

gene_df.to_csv(
    OUTPUT_CSV.replace(".csv", "_genes.csv"),
    index=False
)

print("\nFinished!")