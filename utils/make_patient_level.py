# 26.05.25

import pandas as pd

INPUT_CSV = "/media/user/data/GRAM/dataset_csv/tcga_brca_all_clean.csv.zip"

OUTPUT_CSV = "/media/user/data/GRAM/dataset_csv/brca_patient_level.csv"

df = pd.read_csv(INPUT_CSV)


# 非gene列
meta_cols = [
    'case_id',
    'slide_id',
    'site',
    'is_female',
    'oncotree_code',
    'age',
    'survival_months',
    'censorship',
    'train'
]


# gene列
gene_cols = [
    c for c in df.columns
    if c not in meta_cols
]


# 对同一病人聚合
patient_df = df.groupby("case_id")[gene_cols].mean()


# 保留meta信息
meta_df = df.groupby("case_id").first()[[
    'site',
    'is_female',
    'oncotree_code',
    'age',
    'survival_months',
    'censorship',
    'train'
]]


# 合并
final_df = pd.concat(
    [meta_df, patient_df],
    axis=1
)


# 保存
final_df.to_csv(
    OUTPUT_CSV
)

print(final_df.shape)

print("Finished!")