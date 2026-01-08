import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

import numpy as np
from tqdm import tqdm
# from data.dataloader import load_surf_data, load_seg_data
from data.dataloader import load_surf_data
from model.net import CortexODE, Unet
from util.mesh import compute_dice

from pytorch3d.loss import chamfer_distance
from pytorch3d.structures import Meshes
from pytorch3d.ops import sample_points_from_meshes

import logging
from torchdiffeq import odeint_adjoint as odeint
from config import load_config

import os
import pandas as pd

from pytorch3d.loss import mesh_laplacian_smoothing

def train_surf(config):
    """
    Training CortexODE for cortical surface reconstruction
    using adjoint sensitivity method proposed in neural ODE
    
    For original neural ODE paper please see:
    - Chen et al. Neural ordinary differential equations. NeurIPS, 2018.
      Paper: https://arxiv.org/abs/1806.07366v5
      Code: https://github.com/rtqichen/torchdiffeq
    
    Note: using seminorm in adjoint method can accelerate the training, but it
    will cause exploding gradients for explicit methods in our experiments.

    For seminorm please see:
    - Patrick et al. Hey, that's not an ODE: Faster ODE Adjoints via Seminorms. ICML, 2021.
      Paper: https://arxiv.org/abs/2009.09457
      Code: https://github.com/patrick-kidger/FasterNeuralDiffEq

    Configurations (see config.py):
    model_dir: directory to save your checkpoints
    data_name: [5T, hcp, adni, ...]
    surf_type: [outer, wm, gm]
    surf_hemi: [lh, rh]
    """
    
    # --------------------------
    # load configuration
    # --------------------------
    model_dir = config.model_dir
    data_name = config.data_name
    surf_type = config.surf_type
    surf_hemi = config.surf_hemi
    device = config.device
    tag = config.tag
    
    n_epochs = config.n_epochs
    n_samples = config.n_samples
    lr = config.lr
    
    C = config.dim_h     # hidden dimension of features
    K = config.kernel_size    # kernel / cube size
    Q = config.n_scale    # multi-scale input
    
    step_size = config.step_size    # step size of integration
    solver = config.solver    # ODE solver
    
    # create log file
    logging.basicConfig(filename=model_dir+'/model_'+surf_type+'_'+data_name+'_'+surf_hemi+'_'+tag+'.log',
                        level=logging.INFO, format='%(asctime)s %(message)s')


    # --------------------------
    # read CSV to get train/valid subjects
    # --------------------------
    split_csv = os.path.join(config.datasplit_csv)
    split_df = pd.read_csv(split_csv)
    
    train_subjects = split_df[split_df["split"] == "train"]["subject_id"].tolist()
    valid_subjects = split_df[split_df["split"] == "valid"]["subject_id"].tolist()
    # 测试代码有效性
    valid_subjects = train_subjects

    logging.info(f"{len(train_subjects)} train subjects, {len(valid_subjects)} valid subjects")

    # --------------------------
    # load dataset
    # --------------------------
    logging.info("load dataset ...")
    trainset = load_surf_data(config, subject_list=train_subjects)
    validset = load_surf_data(config, subject_list=valid_subjects)

    trainloader = DataLoader(trainset, batch_size=1, shuffle=True)
    validloader = DataLoader(validset, batch_size=1, shuffle=False)

    # --------------------------
    # initialize models
    # --------------------------
    logging.info("initalize model ...")
    cortexode = CortexODE(dim_in=3, dim_h=C, kernel_size=K, n_scale=Q).to(device)
    optimizer = optim.Adam(cortexode.parameters(), lr=lr)
    # <<< 添加学习率调度器 >>>
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',        # val_error 越小越好
        factor=0.5,        # 每次降为原来的一半
        patience=5,       # 连续 20 个 epoch 没下降就降 lr
        min_lr=1e-6,       # 最小学习率
        verbose=True       # 打印信息
    )

    T = torch.Tensor([0,1]).to(device)    # integration time interval for ODE
    # # cs 多积分
    # num_steps = 5
    # T = torch.linspace(0, 1, num_steps).to(device)  # [0, 0.25, 0.5, 0.75, 1]

    # <<< 加载预训练模型权重 >>>
    pretrained_path = config.pretrained_path
    if pretrained_path is not None and pretrained_path != '':
        try:
            cortexode.load_state_dict(torch.load(pretrained_path, map_location=device))
            logging.info(f"✅ Successfully loaded pretrained model from {pretrained_path}")
        except Exception as e:
            logging.warning(f"❌ Failed to load pretrained model: {e}")
    # --------------------------
    # training
    # --------------------------
    logging.info("start training ...")
    for epoch in tqdm(range(n_epochs+1)):
        avg_loss = []

        avg_total_loss = []
        avg_mse_loss = []
        avg_smooth_loss = []

        for idx, data in enumerate(trainloader):
            volume_in, v_in, v_gt, f_in, f_gt = data

            optimizer.zero_grad()
           
            volume_in = volume_in.to(device).float()
            v_in = v_in.to(device)
            f_in = f_in.to(device)
            v_gt = v_gt.to(device)
            f_gt = f_gt.to(device)
            
            # cortexode.set_data(v_in, volume_in)    # set the input data
            # patch = extract_patch(volume_in, v_in, K).to(device)

            cortexode.set_data(v_in, volume_in)

            if surf_type == 'wm':    # training with randomly sampled points
                ### integration using seminorm (not recommended)
                # v_out = odeint(cortexode, v_in, t=T, method=solver,
                #                options=dict(step_size=step_size), adjoint_options=dict(norm='seminorm'))[-1]
                
                ### integration without seminorm
                v_out = odeint(cortexode, v_in, t=T, method=solver,
                               options=dict(step_size=step_size))[-1]
                mesh_out = Meshes(verts=v_out, faces=f_in)
                mesh_gt = Meshes(verts=v_gt, faces=f_gt)
                v_out = sample_points_from_meshes(mesh_out, n_samples)
                v_gt = sample_points_from_meshes(mesh_gt, n_samples)
                # scale by 1e3 since the coordinates are rescaled to [-1,1]
                loss = 1e3 * chamfer_distance(v_out, v_gt)[0]    # chamfer loss
                
            elif surf_type == 'gm':    # training with vertices
                v_out = odeint(cortexode, v_in, t=T, method=solver,
                               options=dict(step_size=step_size))[-1]
                loss = 1e3 * nn.MSELoss()(v_out, v_gt)

            elif surf_type == 'outer' or surf_type == 'inner':    # training with vertices 低信号层外表面
                v_out = odeint(cortexode, v_in, t=T, method=solver,
                               options=dict(step_size=step_size))[-1]
               
                loss = 1e3 * nn.MSELoss()(v_out, v_gt)    # 原来的MSE LOSS
                # loss = 1e3 * chamfer_distance(v_out, v_gt)[0]    # chamfer loss
                # loss = 1e3 * weighted_l2_loss(v_out, v_gt, alpha=1.5) # 
                # loss = nn.MSELoss()(v_out, v_gt)
                # print(f"v_in[0]:{v_in[0]}, v_out[0]:{v_out[0]}, v_gt[0]:{v_gt}, loss:{loss}", flush=True)
                # # 平滑正则项：拉普拉斯平滑
                # mesh_out = Meshes(verts=v_out, faces=f_in)
                # laplacian_loss = 1e3 * mesh_laplacian_smoothing(mesh_out, method='uniform')  # 或 'cot'

                # # 总损失（权重可调）
                # loss = 1 * mse_loss + 0 * laplacian_loss  # 初始建议权重 0.1，可调整
                # # 分别记录各项
                # avg_total_loss.append(loss.item())
                # avg_mse_loss.append(mse_loss.item())
                # avg_smooth_loss.append(laplacian_loss.item())



            avg_loss.append(loss.item())
            loss.backward()
            optimizer.step()

        logging.info('epoch:{}, loss:{}'.format(epoch, np.mean(avg_loss)))
        # # cs
        # # === Logging ===
        # log_msg = f'epoch:{epoch}, total_loss:{np.mean(avg_total_loss):.6f}'
        # if surf_type == 'outer':
        #     log_msg += f', mse_loss:{np.mean(avg_mse_loss):.6f}, smooth_loss:{np.mean(avg_smooth_loss):.6f}'
        # logging.info(log_msg)
        
        if epoch % 20 == 0:
            logging.info('-------------validation--------------')
            with torch.no_grad():
                valid_error = []
                for idx, data in enumerate(validloader):
                    volume_in, v_in, v_gt, f_in, f_gt = data
                    # cs 去除了这个
                    # optimizer.zero_grad()

                    volume_in = volume_in.to(device).float()
                    v_in = v_in.to(device)
                    v_gt = v_gt.to(device)
                    f_gt = f_gt.to(device)

                    cortexode.set_data(v_in, volume_in)

                    v_out = odeint(cortexode, v_in, t=T, method=solver,
                                   options=dict(step_size=step_size))[-1]
                    # valid_error.append(1e3 * chamfer_distance(v_out, v_gt)[0].item())
                    valid_error.append(1e3 * nn.MSELoss()(v_out, v_gt).item())
                    # valid_error.append(1e3 * weighted_l2_loss(v_out, v_gt, alpha=1.5).item())    

                logging.info('epoch:{}, validation error:{}'.format(epoch, np.mean(valid_error)))
                logging.info('-------------------------------------')
                # <<< 更新学习率调度器 >>>
                scheduler.step(np.mean(valid_error))
                # ✅ 打印当前学习率
                current_lr = optimizer.param_groups[0]['lr']
                logging.info('epoch:{}, current learning rate: {:.2e}'.format(epoch, current_lr))
                logging.info('-------------------------------------')
        # save model checkpoints 
        if epoch % 10 == 0:
            torch.save(cortexode.state_dict(), model_dir+'/model_'+surf_type+'_'+\
                       data_name+'_'+surf_hemi+'_'+tag+'_'+str(epoch)+'epochs.pt')

    # save the final model
    torch.save(cortexode.state_dict(), model_dir+'/model_'+surf_type+'_'+\
               data_name+'_'+surf_hemi+'_'+tag+'.pt')
    
def extract_patch(volume, points, K):
    patches = []
    r = K // 2
    for p in points:
        x, y, z = p.long()
        patch = volume[
            x-r:x+r+1,
            y-r:y+r+1,
            z-r:z+r+1
        ]
        # padding if out of bounds
        patch = F.pad(patch, 
                      (max(0,-(z-r)),max(0,z+r+1-volume.shape[2]),
                       max(0,-(y-r)),max(0,y+r+1-volume.shape[1]),
                       max(0,-(x-r)),max(0,x+r+1-volume.shape[0])))
        patches.append(patch)
    return torch.stack(patches)

# caoshui 
def weighted_l2_loss(v_pred, v_gt, alpha=1.5):
    """
    v_pred, v_gt: [B, N, 3] or [N, 3], in normalized space (e.g., [-1, 1])
    """
    dist = torch.norm(v_pred - v_gt, dim=-1)      # [N] or [B, N]
    weight = torch.exp(alpha * dist)              # emphasize large errors
    loss = (weight * dist ** 2).mean()
    return loss

if __name__ == '__main__':
    config = load_config()
    train_surf(config)
    # if config.train_type == 'surf':
    #     train_surf(config)
    # elif config.train_type == 'seg':
    #     train_seg(config)