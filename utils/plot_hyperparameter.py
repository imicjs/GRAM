import os
import glob
import re

import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# 字体设置：Aptos
plt.rcParams["font.family"] = "Aptos"

plt.rcParams["mathtext.fontset"] = "custom"
plt.rcParams["mathtext.rm"] = "Aptos"
plt.rcParams["mathtext.it"] = "Aptos:italic"
plt.rcParams["mathtext.bf"] = "Aptos:bold"



RESULT_DIR = "/media/user/data/GRAM/cindex_results_coxattn"

OUTPUT_DIR = os.path.join(
    RESULT_DIR,
    "hyperparameter_figures"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# 数据集
DATASETS = [
    "BLCA",
    "BRCA",
    "GBMLGG",
    "LUAD",
    "UCEC"
]


# K
K_VALUES = [
    1,
    2,
    5,
    10,
    20,
    50,
    100
]

FIXED_BETA_FOR_K = 10
FIXED_ALPHA_FOR_K = 5


# Alpha
ALPHA_VALUES = [
    0,
    0.1,
    0.2,
    0.5,
    1,
    2,
    5,
    10,
    20
]

FIXED_K_FOR_ALPHA = 20
FIXED_BETA_FOR_ALPHA = 10


# Beta
BETA_VALUES = [
    0.01,
    0.1,
    0.5,
    1,
    5,
    10,
    20
]

FIXED_K_FOR_BETA = 20
FIXED_ALPHA_FOR_BETA = 5


# 识别数据集
def get_dataset_from_filename(filename):

    filename_lower = filename.lower()

    for dataset in DATASETS:

        if dataset.lower() in filename_lower:
            return dataset

    return None


# 解析参数
def parse_parameters(param_string):

    pattern = (
        r"^K"
        r"(?P<K>[-+]?\d*\.?\d+)"
        r"_b"
        r"(?P<beta>[-+]?\d*\.?\d+)"
        r"_a"
        r"(?P<alpha>[-+]?\d*\.?\d+)"
        r"$"
    )

    match = re.match(
        pattern,
        str(param_string)
    )

    if match is None:

        return pd.Series({
            "K": np.nan,
            "beta": np.nan,
            "alpha": np.nan
        })

    return pd.Series({

        "K": float(
            match.group("K")
        ),

        "beta": float(
            match.group("beta")
        ),

        "alpha": float(
            match.group("alpha")
        )
    })


# 读取单个数据集
def load_one_dataset(filepath):

    filename = os.path.basename(filepath)

    dataset = get_dataset_from_filename(filename)

    if dataset is None:

        print(
            f"警告：无法从文件名识别数据集：{filename}"
        )

        return None


    print()
    print("=" * 70)
    print(f"读取数据集：{dataset}")
    print(f"文件：{filename}")
    print("=" * 70)


    # 读取 CSV
    df = pd.read_csv(filepath)

    print(
        "原始列名：",
        df.columns.tolist()
    )


    # 检查必要列
    if "Unnamed: 0" not in df.columns:

        raise ValueError(
            f"\n{filename} 中没有找到 'Unnamed: 0' 列。"
        )


    if "mean" not in df.columns:

        raise ValueError(
            f"\n{filename} 中没有找到 'mean' 列。"
        )


    # 只保留需要的列
    df = df[
        [
            "Unnamed: 0",
            "mean"
        ]
    ].copy()


    # mean 转换成数值
    df["mean"] = pd.to_numeric(
        df["mean"],
        errors="coerce"
    )


    # 解析 K / beta / alpha
    parameters = df[
        "Unnamed: 0"
    ].apply(parse_parameters)


    df = pd.concat(
        [
            df,
            parameters
        ],
        axis=1
    )


    df["dataset"] = dataset


    # 删除解析失败的数据
    before = len(df)

    df = df.dropna(
        subset=[
            "K",
            "beta",
            "alpha",
            "mean"
        ]
    )

    after = len(df)


    if before != after:

        print(
            f"警告：{before - after} 行参数解析失败，"
            f"这些行已删除。"
        )


    # 打印参数信息
    print(
        "K =",
        sorted(df["K"].unique())
    )

    print(
        "beta =",
        sorted(df["beta"].unique())
    )

    print(
        "alpha =",
        sorted(df["alpha"].unique())
    )

    print(
        f"有效实验数量 = {len(df)}"
    )


    return df


# 搜索 CSV
csv_files = glob.glob(
    os.path.join(
        RESULT_DIR,
        "*.csv"
    )
)


if len(csv_files) == 0:

    raise FileNotFoundError(

        "\n没有找到 CSV 文件。\n"

        f"当前 RESULT_DIR：\n"
        f"{RESULT_DIR}\n\n"

        "请检查 RESULT_DIR 是否正确。"
    )


# 打印找到的 CSV
print()
print("=" * 70)
print("发现以下 CSV 文件")
print("=" * 70)


for file in csv_files:

    print(
        os.path.basename(file)
    )


# 读取所有数据集
all_data = []


for filepath in csv_files:

    filename = os.path.basename(filepath)

    # 避免把之前生成的结果文件再次读取
    if filename.startswith("hyperparameter_"):

        continue


    result = load_one_dataset(
        filepath
    )


    if result is not None:

        all_data.append(result)


# 合并
if len(all_data) == 0:

    raise RuntimeError(
        "没有成功读取任何数据集。"
    )


data = pd.concat(
    all_data,
    ignore_index=True
)


# 打印最终数据
print()
print("=" * 70)
print("最终用于绘图的数据")
print("=" * 70)

print(
    data[
        [
            "dataset",
            "Unnamed: 0",
            "K",
            "beta",
            "alpha",
            "mean"
        ]
    ].to_string(index=False)
)


# x 轴数值格式化
def format_x_value(value):

    value = float(value)

    # 整数显示为整数
    if abs(
        value - round(value)
    ) < 1e-10:

        return str(
            int(round(value))
        )

    # 非整数使用简洁格式
    return f"{value:g}"


# 绘图函数
def plot_hyperparameter(
        data,
        parameter,
        parameter_values,
        fixed_parameters,
        title,
        x_label,
        output_filename):


    print()
    print("=" * 70)
    print(f"开始绘制：{parameter}")
    print("=" * 70)


    # 创建图
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )


    # 绘制五个数据集
    for dataset in DATASETS:

        subset = data[
            data["dataset"] == dataset
        ].copy()


        # 固定其他参数
        for (
            fixed_parameter,
            fixed_value
        ) in fixed_parameters.items():

            subset = subset[
                np.isclose(
                    subset[fixed_parameter],
                    fixed_value
                )
            ]


        # 保留当前参数
        subset = subset[
            subset[parameter].isin(
                parameter_values
            )
        ]


        # 排序
        subset = subset.sort_values(
            parameter
        )


        #
        if len(subset) == 0:

            print(
                f"警告：{dataset} 没有找到 "
                f"{parameter} 对应的数据。"
            )

            continue


        # 打印数据
        print()
        print(
            f"{dataset} - {parameter}"
        )

        print(
            subset[
                [
                    parameter,
                    "mean"
                ]
            ].to_string(
                index=False
            )
        )


        # 绘制曲线
        ax.plot(
            subset[parameter],
            subset["mean"],
            marker="o",
            linewidth=2,
            markersize=6,
            label=dataset
        )


    # 坐标轴标签
    ax.set_xlabel(
        x_label,
        fontsize=14,
        labelpad=8
    )

    ax.set_ylabel(
        "C-index",
        fontsize=14,
        labelpad=8
    )


    # 标题
    ax.set_title(
        title,
        fontsize=15,
        pad=10
    )


    # 设置 x 轴位置
    ax.set_xticks(
        parameter_values
    )


    # ========================================================
    # 设置 x 轴标签
    # ========================================================

    if parameter == "beta":

        x_labels = []

        for value in parameter_values:

            value = float(value)

            # ------------------------------------------------
            # 隐藏 beta = 0.1 和 beta = 0.5
            # ------------------------------------------------

            if (
                np.isclose(value, 0.1)
                or
                np.isclose(value, 0.5)
            ):

                x_labels.append("")

            else:

                x_labels.append(
                    format_x_value(value)
                )

    if parameter == "alpha":

        x_labels = []

        for value in parameter_values:

            value = float(value)

            if (
                np.isclose(value, 0.1)
                or
                np.isclose(value, 0.2)
            ):

                x_labels.append("")

            else:

                x_labels.append(
                    format_x_value(value)
                )

    else:

        x_labels = [
            format_x_value(value)
            for value in parameter_values
        ]



    # 应用 x 轴标签
    ax.set_xticklabels(
        x_labels,
        fontsize=10,
        rotation=45,
        ha="right"
    )


    # tick 参数
    ax.tick_params(
        axis="x",
        pad=6
    )

    ax.tick_params(
        axis="y",
        labelsize=11
    )


    # x 轴边距
    ax.margins(
        x=0.03
    )


    # 网格
    ax.grid(
        True,
        linestyle="--",
        linewidth=0.6,
        alpha=0.3
    )


    # 图例
    ax.legend(
        fontsize=10,
        frameon=True
    )


    # 自动调整布局
    fig.tight_layout(
        rect=[
            0,
            0.05,
            1,
            1
        ]
    )


    # 保存
    output_path = os.path.join(
        OUTPUT_DIR,
        output_filename
    )


    fig.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight"
    )


    plt.close(fig)


    print(
        f"\n图片已保存：{output_path}"
    )


# 绘制 K
plot_hyperparameter(

    data=data,

    parameter="K",

    parameter_values=K_VALUES,

    fixed_parameters={
        "beta": FIXED_BETA_FOR_K,
        "alpha": FIXED_ALPHA_FOR_K
    },

    title=(
        r"Effect of $K$"
        "\n"
        r"($\beta=10,\ \alpha=5$)"
    ),

    x_label=r"$K$",

    output_filename="hyperparameter_K.png"
)


# 绘制 Alpha
plot_hyperparameter(

    data=data,

    parameter="alpha",

    parameter_values=ALPHA_VALUES,

    fixed_parameters={
        "K": FIXED_K_FOR_ALPHA,
        "beta": FIXED_BETA_FOR_ALPHA
    },

    title=(
        r"Effect of $\alpha$"
        "\n"
        r"($K=20,\ \beta=10$)"
    ),

    x_label=r"$\alpha$",

    output_filename="hyperparameter_alpha.png"
)


# 绘制 Beta
plot_hyperparameter(

    data=data,

    parameter="beta",

    parameter_values=BETA_VALUES,

    fixed_parameters={
        "K": FIXED_K_FOR_BETA,
        "alpha": FIXED_ALPHA_FOR_BETA
    },

    title=(
        r"Effect of $\beta$"
        "\n"
        r"($K=20,\ \alpha=5$)"
    ),

    x_label=r"$\beta$",

    output_filename="hyperparameter_beta.png"
)


# 完成
print()
print("=" * 70)
print("全部绘图完成！")
print("=" * 70)

print()
print("输出目录：")
print(OUTPUT_DIR)

print()
print("生成的三张图片：")

print(
    "1. hyperparameter_K.png"
)

print(
    "2. hyperparameter_alpha.png"
)

print(
    "3. hyperparameter_beta.png"
)

print()
print("程序结束。")