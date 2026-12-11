import os
import pickle
import h5py
import numpy as np
from tqdm import tqdm
from sklearn.cluster import KMeans
from multiprocessing import Pool, cpu_count

# === 配置区 ===
root_dir = "/media/user/data/GRAM_data"  # 所有癌种的上级目录
num_clusters = 32
num_workers = max(1, cpu_count() // 2)  # CPU 使用核心数


def process_slide(args):
    """处理单个 WSI 文件"""
    data_dir, fname = args
    if not fname.endswith(".h5"):
        return None

    slide_id = fname.replace(".h5", "")
    file_path = os.path.join(data_dir, fname)

    try:
        with h5py.File(file_path, "r") as f:
            feats = f["features"][:]  # 从 'features' 键读取特征
    except Exception as e:
        print(f"Error reading {slide_id}: {e}")
        return None

    if feats.shape[0] < num_clusters:
        print(f"Warning: {slide_id} has only {feats.shape[0]} patches, skipping.")
        return None

    try:
        kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init=5)
        cluster_ids = kmeans.fit_predict(feats)
        return (slide_id, cluster_ids)
    except Exception as e:
        print(f"Clustering failed for {slide_id}: {e}")
        return None


def process_dataset(data_dir):
    """处理单个癌种数据文件夹"""
    print(f"\nProcessing dataset: {data_dir}")
    save_path = os.path.join(data_dir, "fast_cluster_ids.pkl")

    fnames = [f for f in os.listdir(data_dir) if f.endswith(".h5")]
    if len(fnames) == 0:
        print(f"No .h5 files found in {data_dir}, skipping.")
        return

    cluster_dict = {}
    with Pool(processes=num_workers) as pool:
        args_list = [(data_dir, f) for f in fnames]
        for result in tqdm(pool.imap_unordered(process_slide, args_list), total=len(fnames)):
            if result is not None:
                slide_id, cluster_ids = result
                cluster_dict[slide_id] = cluster_ids

    with open(save_path, "wb") as f:
        pickle.dump(cluster_dict, f)

    print(f"Saved fast_cluster_ids.pkl for {len(cluster_dict)} WSI to {save_path}")


if __name__ == "__main__":
    print(f"Root directory: {root_dir}")
    print(f"Using {num_workers} parallel workers, {num_clusters} clusters per WSI.\n")

    # 遍历根目录下的所有子文件夹
    for folder in sorted(os.listdir(root_dir)):
        subdir = os.path.join(root_dir, folder)
        if os.path.isdir(subdir):
            process_dataset(subdir)
