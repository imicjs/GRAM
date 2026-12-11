import os
import argparse
import numpy as np
import pandas as pd
# from utils.dataset_survival_for_splits import Generic_WSI_Survival_Dataset, generate_split
from datasets.dataset_survival import Generic_WSI_Survival_Dataset
from utils.utils import generate_split


def save_splits(split_ids, column_keys, filename, boolean_style=False):
    splits = split_ids
    if not boolean_style:
        df = pd.concat(splits, ignore_index=True, axis=1)
        df.columns = column_keys
    else:
        df = pd.concat(splits, ignore_index=True, axis=0)
        index = df.values.tolist()
        one_hot = np.eye(len(splits)).astype(bool)
        bool_array = np.repeat(one_hot, [len(dset) for dset in splits], axis=0)
        df = pd.DataFrame(bool_array, index=index, columns=['train', 'val', 'test'])
    df.to_csv(filename)


def main():
    parser = argparse.ArgumentParser(description="Creating splits for survival dataset (patient-level stratified)")
    parser.add_argument("--csv_path", type=str, help="path to survival csv file",
                        default=r"/home/user/data/GRAM/dataset_csv/tcga_ucec_all_clean.csv")
    parser.add_argument("--n_bins", type=int, default=4, help="number of survival bins (default: 4)")
    parser.add_argument("--seed", type=int, default=2025, help="random seed (default: 1)")
    parser.add_argument("--k", type=int, default=5, help="number of folds (default: 10)")
    parser.add_argument("--label_frac", type=float, default=1.0, help="fraction of labeled samples (default: 1.0)")
    parser.add_argument("--val_frac", type=float, default=0.2, help="fraction for validation (default: 0.1)")
    parser.add_argument("--test_frac", type=float, default=0, help="fraction for test (default: 0.1)")
    parser.add_argument("--out_dir", type=str, default=r"/home/user/data/GRAM/splits", help="output directory")
    args = parser.parse_args()

    dataset = Generic_WSI_Survival_Dataset(
        csv_path=args.csv_path,
        n_bins=args.n_bins,
        shuffle=False,
        seed=args.seed,
        print_info=True,
        patient_strat=True
    )

    num_per_cls = np.array([len(cls_ids) for cls_ids in dataset.patient_cls_ids])
    val_num = np.round(num_per_cls * args.val_frac).astype(int)
    test_num = np.round(num_per_cls * args.test_frac).astype(int)

    if args.label_frac > 0:
        label_fracs = [args.label_frac]
    else:
        label_fracs = [0.1, 0.25, 0.5, 0.75, 1.0]

    os.makedirs(args.out_dir, exist_ok=True)

    args.study = "_".join(os.path.basename(args.csv_path).split("_")[:2])

    for lf in label_fracs:
        split_dir = os.path.join(args.out_dir, f"{args.k}foldcv", args.study)
        os.makedirs(split_dir, exist_ok=True)

        split_gen = generate_split(
            n_splits=args.k,
            val_num=val_num,
            test_num=test_num,
            label_frac=lf,
            seed=args.seed,
            cls_ids=dataset.patient_cls_ids,
            samples=len(dataset.patient_data["case_id"])
        )

        for i in range(args.k):
            ids = next(split_gen)
            train_ids, val_ids, test_ids = ids

            case_ids = np.array(dataset.patient_data["case_id"])
            train_cases = case_ids[train_ids]
            val_cases = case_ids[val_ids]
            test_cases = case_ids[test_ids]

            split_ids = [pd.Series(train_cases, name="train"),
                         pd.Series(val_cases, name="val"),
                         pd.Series(test_cases, name="test")]

            save_splits(split_ids, ["train", "val", "test"],
                        os.path.join(split_dir, f"splits_{i}.csv"))
            save_splits(split_ids, ["train", "val", "test"],
                        os.path.join(split_dir, f"splits_{i}_bool.csv"),
                        boolean_style=True)

            inv_label_dict = {v: k for k, v in dataset.label_dict.items()}
            label_names = [str(inv_label_dict[idx]) for idx in sorted(inv_label_dict.keys())]
            descriptor_df = pd.DataFrame(0, index=label_names, columns=["train", "val", "test"])

            all_split_labels = [
                dataset.patient_data["label"][train_ids],
                dataset.patient_data["label"][val_ids],
                dataset.patient_data["label"][test_ids]
            ]

            for col_name, labels in zip(["train", "val", "test"], all_split_labels):
                unique, counts = np.unique(labels, return_counts=True)
                for u, c in zip(unique, counts):
                    descriptor_df.loc[str(inv_label_dict[int(u)]), col_name] = c

            descriptor_path = os.path.join(split_dir, f"splits_{i}_descriptor.csv")
            descriptor_df.to_csv(descriptor_path)
            print(f"Saved descriptor: {descriptor_path}")

    print("\nAll survival splits generated successfully!\n")


if __name__ == "__main__":
    main()