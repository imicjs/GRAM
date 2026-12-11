import pandas as pd
import numpy as np

from lifelines import CoxPHFitter
from tqdm import tqdm

# 1：patient-level csv
INPUT_CSV = "/media/user/data/GRAM/dataset_csv/brca_patient_level.csv"


# 2：原始signature
SIGNATURE_CSV = "/media/user/data/GRAM/dataset_csv/signatures.csv"


# 3：输出signature
OUTPUT_SIGNATURE = "/media/user/data/GRAM/dataset_csv/signatures_brca.csv"


# 4：每组保留多少gene
TOPK_PER_GROUP = [
    32,
    64,
    128,
    128,
    256,
    128
]

# 读取数据
df = pd.read_csv(
    INPUT_CSV,
    low_memory=False
)

sig_df = pd.read_csv(SIGNATURE_CSV)

print("Patient-level shape:", df.shape)


# survival
survival_time = df["survival_months"]

# 1=death
# 0=censored
event = (df["censorship"] == 0).astype(int)

# 非gene列
meta_cols = [
    'case_id',
    'site',
    'is_female',
    'oncotree_code',
    'age',
    'survival_months',
    'censorship',
    'train'
]

# gene列
all_gene_cols = [
    c for c in df.columns
    if c not in meta_cols
]

print("Total omic features:", len(all_gene_cols))


# 保存结果
selected_signature_dict = {}


# 对6组分别筛选
for group_idx, group_name in enumerate(sig_df.columns):

    print("\n================================================")
    print("GROUP:", group_name)
    print("================================================")


    # 当前group基因
    group_genes = (
        sig_df[group_name]
        .dropna()
        .tolist()
    )

    print("Original signature genes:", len(group_genes))


    # gene-level匹配
    gene_to_modalities = {}

    for g in group_genes:

        # 去掉已有后缀
        base_gene = (
            str(g)
            .replace("_mut", "")
            .replace("_cnv", "")
            .replace("_rnaseq", "")
        )


        # 找到所有模态
        matched_cols = []

        for col in all_gene_cols:

            if (
                col == base_gene
                or col.startswith(base_gene + "_")
            ):
                matched_cols.append(col)


        # 保存
        if len(matched_cols) > 0:

            gene_to_modalities[base_gene] = matched_cols

    print("Matched genes:", len(gene_to_modalities))


    # gene-level Cox
    p_values = []

    for base_gene, modalities in tqdm(
            gene_to_modalities.items()
    ):

        modality_ps = []

        # 每个模态分别做cox
        for gene in modalities:

            # 去掉缺失
            values = df[gene].dropna()

            # 去掉常数gene
            if values.nunique() <= 1:
                continue

            # 去掉低方差gene
            if values.var() < 1e-6:
                continue


            # 构建cox dataframe
            temp_df = pd.DataFrame({
                "gene": df[gene],
                "time": survival_time,
                "event": event
            })


            # 去掉缺失
            temp_df = temp_df.dropna()


            # Cox
            try:

                cph = CoxPHFitter()

                cph.fit(
                    temp_df,
                    duration_col="time",
                    event_col="event"
                )

                p = cph.summary.loc["gene", "p"]


                # 去掉nan
                if np.isnan(p):
                    continue

                modality_ps.append(p)

            except:
                continue


        # 如果所有模态都失败
        if len(modality_ps) == 0:
            continue


        # gene-level聚合
        # 取最小p值
        gene_p = min(modality_ps)

        p_values.append((base_gene, gene_p))


    # usable gene数量
    print("Usable genes:", len(p_values))


    # 按p值排序
    p_values = sorted(
        p_values,
        key=lambda x: x[1]
    )


    # Top-K
    topk = TOPK_PER_GROUP[group_idx]

    selected = [
        x[0]
        for x in p_values[:topk]
    ]


    # 保存
    selected_signature_dict[group_name] = selected

    print("Selected:", len(selected))


    # 打印前10个
    print("\nTop selected genes:")

    for g in selected[:10]:
        print(g)


# 对齐长度
max_len = max([
    len(v)
    for v in selected_signature_dict.values()
])


# 补NaN
for k in selected_signature_dict:

    cur_len = len(selected_signature_dict[k])

    if cur_len < max_len:

        selected_signature_dict[k] += (
            [np.nan] * (max_len - cur_len)
        )


# 保存
new_sig_df = pd.DataFrame(
    selected_signature_dict
)

new_sig_df.to_csv(
    OUTPUT_SIGNATURE,
    index=False
)

print("\n================================================")
print("Finished!")
print("Saved to:")
print(OUTPUT_SIGNATURE)
print("================================================")