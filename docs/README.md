GRAM: Gene-aware Retrieval-Augmented Learning for Multimodal Cancer Survival Prediction
===========

**Summary:** We propose GRAM (Gene Aware Retrieval Augmented Learning for Multimodal Cancer Survival Prediction), a plug and play framework for multi-modal cancer survival prediction. First, to reduce genomic noise, GRAM identifies survival associated genes within gene families using univariate Cox proportional hazards models, thereby constructing a more discriminative genomic representation. The selected gene features are then integrated with pathological features extracted from WSI to generate risk prediction logits and gene family embeddings. To leverage patient level prognostic information, GRAM constructs a retrieval cache using the training patients' gene embeddings as keys and discrete survival labels as values. For each test patient, the framework retrieves similar training patients. Then aggregate their survival labels through weighted aggregation to obtain retrieval logits. These are linearly combined with the base logits, incorporating patient-level evidence into risk prediction without updating the backbone parameters.

<div align="center">
  <img src="fig1.jpg" width="1500px" />
</div>

<br>

<div align="center">
  <img src="fig2.jpg" width="1500px" />
</div>

## Installation

Dependencies are listed in `requirements.txt`. The core packages are:

* PyTorch (`torch`, `torchvision`)
* PyTorch Geometric (`torch-geometric`)
* `numpy`, `pandas`, `scipy`, `scikit-learn`, `h5py`
* `lifelines`, `scikit-survival` (survival analysis)
* `tqdm`, `matplotlib`

Note: `torch` and `torch-geometric` have platform/CUDA-specific wheels. Install PyTorch first following [pytorch.org](https://pytorch.org/get-started/locally/), then `torch-geometric` following [pytorch-geometric.readthedocs.io](https://pytorch-geometric.readthedocs.io/).

Downloading TCGA Data

* To download diagnostic WSIs (formatted as .svs files), molecular feature data and other clinical metadata, please refer to the NIH Genomic Data Commons Data Portal and the cBioPortal. WSIs for each cancer type can be downloaded using the GDC Data Transfer Tool.



## Cox-based Gene Selection (CGS)

GRAM first reduces genomic noise by identifying survival-associated genes within gene families using univariate Cox proportional-hazards models. This stage is implemented in `utils/make_patient_level.py` and `utils/signature_selection.py`.

## Multimodal Survival Prediction (MSP)

`cal_embeddings.py` trains the MCAT co-attention model over 5-fold cross-validation and saves per-fold train/val embeddings (`fold_{fold}_train_embeddings.pt`, `fold_{fold}_val_embeddings.pt`) containing the genomic embeddings `h_omic_bag`, hazard predictions, event times, and censorships.

```bash
CUDA_VISIBLE_DEVICES=0 python cal_embeddings.py --which_splits 5foldcv --split_dir tcga_blca --mode coattn --model_type mcat --fusion concat --apply_sig
```

Results are written to `{results_dir}/{which_splits}/{param_code}/{exp_code}_s{seed}/`. The experiment code encodes the model, loss, and hyperparameters (e.g. `tcga_brca_MCAT_nll_surv_a0.0_5foldcv_gc32_concat_s1`).

## Gene-Aware Retrieval-Augmented Strategy (GRS)

`run_GRS.py` performs TIP-Adapter-style retrieval: for each validation sample it retrieves the top-K training samples from the normalized genomic embedding space, aggregates their one-hot labels, and combines the resulting logits with the model's hazard prediction to refine the survival estimate. It then computes the c-Index.

This script has no command-line arguments; edit the configuration block at the top of the file:

```python
datasets = ["blca", "brca", "gbmlgg", "luad", "ucec"]   # cancer types to evaluate
folds = [0, 1, 2, 3, 4]      # CV folds
K_list = [20]                # number of retrieved neighbors
beta_list = [10]             # temperature for retrieval weights
alpha_list = [10.0, 20.0]    # weight of retrieval logits vs. model hazards
base_path = "/media/user/data/GRAM/results/5foldcv/MCAT_nll_surv_a0.0_5foldcv_gc32_concat"
```

Then run:

```bash
python run_GRS.py
```

* `K` — number of top-K training samples retrieved per query.
* `beta` — temperature scaling of the retrieval similarities (`softmax(beta * affinity)`).
* `alpha` — weight of the retrieval logits added to the model logits (`logits + alpha * tip_logits`).

The script grid-searches over `K_list × beta_list × alpha_list` and writes the per-fold c-Index to `{dataset}_attn_cindex_results.csv`. Make sure `base_path` points to the directory produced by `cal_embeddings.py`.
