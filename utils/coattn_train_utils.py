import numpy as np
import torch
import pickle
from utils.utils import *
import os
import tqdm
from collections import OrderedDict

from argparse import Namespace
from lifelines.utils import concordance_index
from sksurv.metrics import concordance_index_censored


def train_loop_survival_coattn(epoch, model, loader, optimizer, n_classes, writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., gc=16):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train()
    train_loss_surv, train_loss = 0., 0.

    print('\n')
    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))

    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):

        data_WSI = data_WSI.to(device)
        data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
        data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
        data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
        data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
        data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
        data_omic6 = data_omic6.type(torch.FloatTensor).to(device)
        label = label.type(torch.LongTensor).to(device)
        c = c.type(torch.FloatTensor).to(device)

        # 26.03.10
        # 加了一个元素——>_(embedding)
        # 26.03.11 又加了两个（h_path_bag,h_omic_bag)
        hazards, S, Y_hat, A, _ , _, _ = model(x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2, x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6)
        loss = loss_fn(hazards=hazards, S=S, Y=label, c=c)
        loss_value = loss.item()

        if reg_fn is None:
            loss_reg = 0
        else:
            loss_reg = reg_fn(model) * lambda_reg

        risk = -torch.sum(S, dim=1).detach().cpu().numpy()
        all_risk_scores[batch_idx] = risk
        all_censorships[batch_idx] = c.item()
        all_event_times[batch_idx] = event_time

        train_loss_surv += loss_value
        train_loss += loss_value + loss_reg

        if (batch_idx + 1) % 100 == 0:
            print('batch {}, loss: {:.4f}, label: {}, event_time: {:.4f}, risk: {:.4f}, bag_size:'.format(batch_idx, loss_value + loss_reg, label.item(), float(event_time), float(risk)))
        loss = loss / gc + loss_reg
        loss.backward()

        if (batch_idx + 1) % gc == 0:
            optimizer.step()
            optimizer.zero_grad()

    # calculate loss and error for epoch
    train_loss_surv /= len(loader)
    train_loss /= len(loader)
    c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
    print('Epoch: {}, train_loss_surv: {:.4f}, train_loss: {:.4f}, train_c_index: {:.4f}'.format(epoch, train_loss_surv, train_loss, c_index))

    if writer:
        writer.add_scalar('train/loss_surv', train_loss_surv, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/c_index', c_index, epoch)


def validate_survival_coattn(cur, epoch, model, loader, n_classes, early_stopping=None, monitor_cindex=None, writer=None, loss_fn=None, reg_fn=None, lambda_reg=0., results_dir=None):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    val_loss_surv, val_loss = 0., 0.
    all_risk_scores = np.zeros((len(loader)))
    all_censorships = np.zeros((len(loader)))
    all_event_times = np.zeros((len(loader)))

    for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):

        data_WSI = data_WSI.to(device)
        data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
        data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
        data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
        data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
        data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
        data_omic6 = data_omic6.type(torch.FloatTensor).to(device)
        label = label.type(torch.LongTensor).to(device)
        c = c.type(torch.FloatTensor).to(device)

        with torch.no_grad():
            #26.03.10
            #加了一个元素——>_(embedding)
            #26.03.11 又加了两个（h_path_bag,h_omic_bag)
            hazards, S, Y_hat, A, _, _, _ = model(x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2, x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6) # return hazards, S, Y_hat, A_raw, results_dict

        loss = loss_fn(hazards=hazards, S=S, Y=label, c=c, alpha=0)
        loss_value = loss.item()

        if reg_fn is None:
            loss_reg = 0
        else:
            loss_reg = reg_fn(model) * lambda_reg

        risk = -torch.sum(S, dim=1).cpu().numpy()
        all_risk_scores[batch_idx] = risk
        all_censorships[batch_idx] = c.cpu().numpy()
        all_event_times[batch_idx] = event_time

        val_loss_surv += loss_value
        val_loss += loss_value + loss_reg


    val_loss_surv /= len(loader)
    val_loss /= len(loader)
    c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]

    if writer:
        writer.add_scalar('val/loss_surv', val_loss_surv, epoch)
        writer.add_scalar('val/loss', val_loss, epoch)
        writer.add_scalar('val/c-index', c_index, epoch)

    if early_stopping:
        assert results_dir
        early_stopping(epoch, val_loss_surv, model, ckpt_name=os.path.join(results_dir, "s_{}_minloss_checkpoint.pt".format(cur)))

        if early_stopping.early_stop:
            print("Early stopping")
            return True

    return False


# def summary_survival_coattn(model, loader, n_classes):
#     device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.eval()
#
# # 加
#     all_embeddings = []
#     all_labels = []
#     all_slide_ids = []
# #
#
#     test_loss = 0.
#
#     all_risk_scores = np.zeros((len(loader)))
#     all_censorships = np.zeros((len(loader)))
#     all_event_times = np.zeros((len(loader)))
#
#     slide_ids = loader.dataset.slide_data['slide_id']
#     patient_results = {}
#
#     for batch_idx, (data_WSI, data_omic1, data_omic2, data_omic3, data_omic4, data_omic5, data_omic6, label, event_time, c) in enumerate(loader):
#
#         data_WSI = data_WSI.to(device)
#         data_omic1 = data_omic1.type(torch.FloatTensor).to(device)
#         data_omic2 = data_omic2.type(torch.FloatTensor).to(device)
#         data_omic3 = data_omic3.type(torch.FloatTensor).to(device)
#         data_omic4 = data_omic4.type(torch.FloatTensor).to(device)
#         data_omic5 = data_omic5.type(torch.FloatTensor).to(device)
#         data_omic6 = data_omic6.type(torch.FloatTensor).to(device)
#         label = label.type(torch.LongTensor).to(device)
#         c = c.type(torch.FloatTensor).to(device)
#         slide_id = slide_ids.iloc[batch_idx]
#
# #修改前
#         #with torch.no_grad():
#             #hazards, survival, Y_hat, A  = model(x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2, x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6) # return hazards, S, Y_hat, A_raw, results_dict
# #修改前
#         with torch.no_grad():
#             hazards, survival, Y_hat, A, results_dict = model(
#                 x_path=data_WSI, x_omic1=data_omic1, x_omic2=data_omic2, x_omic3=data_omic3, x_omic4=data_omic4, x_omic5=data_omic5, x_omic6=data_omic6,
#                 return_embedding=True
#             )
#
#         # 加
#         all_embeddings.append(results_dict["fusion"].detach().cpu())
#         all_labels.append(label.detach().cpu())
#         all_slide_ids.append(loader.dataset.slide_data['slide_id'].iloc[batch_idx])
# #
#
#         #risk = np.asscalar(-torch.sum(survival, dim=1).cpu().numpy())
#         #event_time = np.asscalar(event_time)
#         #c = np.asscalar(c)
#
# #改
#         risk = (-torch.sum(survival, dim=1).cpu().numpy()).item()
#         event_time = event_time.item()
#         c = c.item()
# #
#
#         all_risk_scores[batch_idx] = risk
#         all_censorships[batch_idx] = c
#         all_event_times[batch_idx] = event_time
#         patient_results.update({slide_id: {'slide_id': np.array(slide_id), 'risk': risk, 'disc_label': label.item(), 'survival': event_time, 'censorship': c}})
#
#     c_index = concordance_index_censored((1-all_censorships).astype(bool), all_event_times, all_risk_scores, tied_tol=1e-08)[0]
#
# # 加
#     embeddings = torch.cat(all_embeddings, dim=0)
#     labels = torch.cat(all_labels, dim=0)
#
#     save_dict = {
#         "embeddings": embeddings,  # [N, D]
#         "labels": labels,  # [N]
#         "slide_ids": all_slide_ids
#     }
#
#     return patient_results, c_index, save_dict

#修改后
def summary_survival_coattn(model, loader, n_classes, fold_id=None, split_name=None, results_dir=None, is_valid=False):
    import os
    import torch
    import torch.nn.functional as F

    embeddings_and_inputs = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    all_embeddings = []
    all_labels = []
    all_slide_ids = []

    #26.03.30
    #加
    all_S = []
    all_hazards = []
    all_Y_hat = []
    all_A = []

    all_risk_scores = []
    all_censorships = []
    all_event_times = []

    #26.03.11
    #加
    all_h_path = []
    all_h_omic = []

    # 26.04.27
    #加
    all_data_omic1 = []
    all_data_omic2 = []
    all_data_omic3 = []
    all_data_omic4 = []
    all_data_omic5 = []
    all_data_omic6 = []

    # 26.04.28
    # 加
    omic_names = []
    if hasattr(loader.dataset, "omic_names"):
        omic_names = loader.dataset.omic_names

    if omic_names is not None:
        flat_gene_names = []
        for omic in omic_names:
            flat_gene_names.extend(omic)
    else:
        flat_gene_names = None

    slide_ids = loader.dataset.slide_data['slide_id']

    with torch.no_grad():
        for batch_idx, (
            data_WSI,
            data_omic1, data_omic2, data_omic3,
            data_omic4, data_omic5, data_omic6,
            label, event_time, c
        ) in enumerate(loader):

            data_WSI = data_WSI.to(device)
            data_omic1 = data_omic1.float().to(device)
            data_omic2 = data_omic2.float().to(device)
            data_omic3 = data_omic3.float().to(device)
            data_omic4 = data_omic4.float().to(device)
            data_omic5 = data_omic5.float().to(device)
            data_omic6 = data_omic6.float().to(device)

            label = label.long().to(device)
            c = c.float().to(device)

            # 26.04.21 test
            # print(
            #     data_omic1.shape[1],
            #     data_omic2.shape[1],
            #     data_omic3.shape[1],
            #     data_omic4.shape[1],
            #     data_omic5.shape[1],
            #     data_omic6.shape[1],
            # )
            #

            #修改前
            # hazards, S, Y_hat, A, results_dir = model(
            #     x_path=data_WSI,
            #     x_omic1=data_omic1,
            #     x_omic2=data_omic2,
            #     x_omic3=data_omic3,
            #     x_omic4=data_omic4,
            #     x_omic5=data_omic5,
            #     x_omic6=data_omic6,
            #     return_embedding=True
            # )
            # 26.03.10
            #修改后result_dir——>embedding
            #26.03.11
            #加h_path_bag,h_omic_bag
            hazards, S, Y_hat, A, h_path_bag, h_omic_bag, embedding = model(
                x_path=data_WSI,
                x_omic1=data_omic1,
                x_omic2=data_omic2,
                x_omic3=data_omic3,
                x_omic4=data_omic4,
                x_omic5=data_omic5,
                x_omic6=data_omic6,
                return_embedding=True
            )

            # 保存 embedding
            #修改前
            #embedding = results_dir["fusion"]   # [1, D]

            # 26.03.10
            #修改后
            # embedding = embedding.detach().cpu()
            #
            # all_embeddings.append(embedding)

            #26.3.11
            #修改后--让embedding保存为二维的
            emb = embedding.detach().cpu()
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            all_embeddings.append(emb)

            all_labels.append(label.cpu())
            all_slide_ids.append(slide_ids.iloc[batch_idx])

            #26.03.11
            #加
            all_h_path.append(h_path_bag.cpu())
            all_h_omic.append(h_omic_bag.cpu())
            # #26.03.23
            # #轻量化（仅用于brca的训练）
            # all_h_path.append(h_path_bag.mean(dim=0, keepdim=True).cpu())
            # all_h_omic.append(h_omic_bag.mean(dim=0, keepdim=True).cpu())



            #生存信息

            # 26.03.30

            # 改
            # risk = (-torch.sum(S, dim=1)).cpu().item()
            risk = -torch.sum(S, dim=1)
            #改
            # all_risk_scores.append(risk)
            all_risk_scores.append(risk.detach().cpu())

            all_censorships.append(c.cpu().item())
            all_event_times.append(event_time.item())

            #26.03.30
            #加
            all_S.append(S.detach().cpu())
            all_hazards.append(hazards.detach().cpu())
            all_Y_hat.append(Y_hat.detach().cpu())
            # all_A.append(A.detach().cpu())

            # 26.04.27
            # 加
            all_data_omic1.append(data_omic1.cpu())
            all_data_omic2.append(data_omic2.cpu())
            all_data_omic3.append(data_omic3.cpu())
            all_data_omic4.append(data_omic4.cpu())
            all_data_omic5.append(data_omic5.cpu())
            all_data_omic6.append(data_omic6.cpu())

            #

            # embeddings_and_inputs.append(
            #     {
            #         'WSI': data_WSI.cpu().item(),
            #         'data_omic1': data_omic1.cpu().item(),
            #         'data_omic2': data_omic2.cpu().item(),
            #         'data_omic3': data_omic3.cpu().item(),
            #         'data_omic4': data_omic4.cpu().item(),
            #         'data_omic5': data_omic5.cpu().item(),
            #         'data_omic6': data_omic6.cpu().item(),
            #         'label': label.cpu().item(),
            #         'c': c.cpu().item(),
            #         'hazards_pred': hazards.cpu().item(),
            #         'S_pred': S.cpu().item(),
            #         'Y_hat_pred': Y_hat.cpu().item(),
            #         'A_pred': A.cpu().item(),
            #         'embedding': embedding.cpu().item()
            #     }
            # )

    # 拼接

    embeddings = torch.cat(all_embeddings, dim=0)
    labels = torch.cat(all_labels, dim=0)

    #26.03.11
    #加
    h_path = torch.cat(all_h_path, dim=0)

    all_h_omic = torch.cat(all_h_omic, dim=0)

    #26.03.31
    #加（修改h_omic_bag维度)
    num_samples = labels.shape[0]  # 75
    num_tokens = all_h_omic.shape[0] // num_samples  # 6

    h_omic = all_h_omic.view(num_samples, num_tokens, -1)  # [450-->75, 6, 256]

    #26.03.30
    #加
    all_risk_scores = torch.cat(all_risk_scores, dim=0).numpy()

    #加
    all_S = torch.cat(all_S, dim=0)
    all_hazards = torch.cat(all_hazards, dim=0)
    all_Y_hat = torch.cat(all_Y_hat, dim=0)

    # 26.04.27
    # 加
    data_omic1_all = torch.cat(all_data_omic1, dim=0)
    data_omic2_all = torch.cat(all_data_omic2, dim=0)
    data_omic3_all = torch.cat(all_data_omic3, dim=0)
    data_omic4_all = torch.cat(all_data_omic4, dim=0)
    data_omic5_all = torch.cat(all_data_omic5, dim=0)
    data_omic6_all = torch.cat(all_data_omic6, dim=0)


    #保存到磁盘
    if results_dir is not None and fold_id is not None and split_name is not None:
        save_path = os.path.join(
            results_dir,
            f"fold_{fold_id}_{split_name}_embeddings.pt"
        )

        torch.save({
            "slide_ids": all_slide_ids,

            "labels": labels,

            #26.03.23
            #删wsi（仅brca训练）
            # 'WSI': data_WSI.cpu(),#.item(),
            'data_omic1': data_omic1_all.cpu(),#.item(),
            'data_omic2': data_omic2_all.cpu(),#.item(),
            'data_omic3': data_omic3_all.cpu(),#.item(),
            'data_omic4': data_omic4_all.cpu(),#.item(),
            'data_omic5': data_omic5_all.cpu(),#.item(),
            'data_omic6': data_omic6_all.cpu(),#.item(),

            'c': c.cpu(),  # .item(),

            #26.03.30
            #改
            # 'hazards_pred': hazards.cpu(),  # .item(),
            # 'S_pred': S.cpu(),  # .item(),
            # 'Y_hat_pred': Y_hat.cpu(),  # .item(),
            'hazards_pred': all_hazards,  # .item(),
            'S_pred': all_S,  # .item(),
            'Y_hat_pred': all_Y_hat,  # .item(),


            # 26.03.10
            # 修改前
            # 'A_pred': A.cpu(),#.item(),
            # 修改后
            'A_pred': {k: v.cpu() for k, v in A.items()},

            "embeddings": embeddings,
            #'embedding': embedding.cpu().item(),
            #"slide_ids": all_slide_ids

            #26.03.11
            #加
            "h_path_bag": h_path,
            "h_omic_bag": h_omic,

            #26.03.30
            #加
            "event_times": torch.tensor(all_event_times),
            "censorships": torch.tensor(all_censorships),

            # 26.04.28
            # 加
            # "omic_names": omic_names,
            # "omic_sizes": [len(x) for x in omic_names],
            # "gene_names": flat_gene_names,



        }, save_path)

        print(f"Saved embeddings to: {save_path}")

    # 计算 c-index
    from sksurv.metrics import concordance_index_censored
    c_index = concordance_index_censored(
        (1 - np.array(all_censorships)).astype(bool),
        np.array(all_event_times),
        np.array(all_risk_scores),
        tied_tol=1e-08
    )[0]

    return {}, c_index
