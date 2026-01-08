import torch
import torch.nn as nn
from torch.utils.data import Dataset

import os
import numpy as np
from tqdm import tqdm
import nibabel as nib
import trimesh
from data.preprocess import process_volume, process_surface, process_surface_inverse
# from util.mesh import laplacian_smooth, compute_normal


# ----------------------------
#  for surface reconstruction
# ----------------------------

class BrainData():
    """
    v_in: vertices of input surface
    f_in: faces of ground truth surface
    v_gt: vertices of input surface
    f_gt: faces of ground truth surface
    """
    def __init__(self, volume_path, v_in, v_gt, f_in, f_gt):
        self.v_in = torch.Tensor(v_in)

        # 处理字节顺序问题
        f_in = f_in.astype(np.int64).copy()
        f_gt = f_gt.astype(np.int64).copy()

        self.f_in = torch.LongTensor(f_in)
        self.v_gt = torch.Tensor(v_gt)
        self.f_gt = torch.LongTensor(f_gt)
        # self.volume = torch.from_numpy(volume)
        self.volume_path = volume_path
        # free the memory
        volume = []
        v_in = []
        f_in = []
        v_gt = []
        f_gt = []
        
        
class BrainDataset(Dataset):
    def __init__(self, data):
        super(Dataset, self).__init__()
        self.data = data

    def __len__(self):
        return len(self.data)

    # def __getitem__(self, i):
    #     brain = self.data[i]
    #     return brain.volume, brain.v_in, brain.v_gt,\
    #             brain.f_in, brain.f_gt

    def __getitem__(self, i):
        brain = self.data[i]

        # ✅ 仅在取 batch 时加载 MRI
        img = nib.load(brain.volume_path)
        vol = img.get_fdata(dtype=np.float32)  # 减半内存
        # === 2. 根据数据集类型进行处理 ===
        # 假设 brain.data_name 已定义，比如 'hcp'、'adni'、'dhcp' 或 '5T'
        vol = process_volume(vol, data_name='5T')
        # === 🔍 打印统计值（用于调试） ===
        print(f"[VOL STATS] min={vol.min():.3f}, max={vol.max():.3f}, mean={vol.mean():.3f}, std={vol.std():.3f}, shape={vol.shape}", flush=True)
        # === 3. 转换为 torch.Tensor 并返回 ===
        vol = torch.from_numpy(vol)
        return vol, brain.v_in, brain.v_gt, brain.f_in, brain.f_gt

def load_surf_data(config, subject_list=None):
    """
    Load brain MRI and surfaces for given subjects.
    自动跳过读取错误或几何异常的样本。
    """
    import traceback

    data_dir = config.data_dir
    data_name = config.data_name
    surf_type = config.surf_type
    surf_hemi = config.surf_hemi
    device = config.device

    n_inflate = config.n_inflate
    rho = config.rho
    lambd = config.lambd

    if subject_list is None:
        subject_list = sorted(os.listdir(data_dir))

    data_list = []
    skipped = 0

    for subid in tqdm(subject_list):
        try:
            # ------- load brain MRI -------
            if data_name == '5T':
                mri_path = os.path.join(data_dir, subid, "image", "brain_high.nii.gz")
                if not os.path.exists(mri_path):
                    print(f"[Warning] MRI not found: {mri_path}", flush=True)
                    skipped += 1
                    continue

                brain = nib.load(mri_path)
                brain_arr = brain.get_fdata()

                if brain_arr is None or np.all(brain_arr == 0):
                    print(f"[Warning] Empty MRI volume for {subid}")
                    skipped += 1
                    continue
    
            # ------- outer surface reconstruction -------
            if surf_type == 'outer' or surf_type == 'inner':
    
                if surf_type == 'outer':
                    # 尝试输入是pial 从pial开始形变
                    initial_surf_path = os.path.join(
                        data_dir, subid, "surf", f"{surf_hemi}.pial"
                    )
                    print("pial", flush=True)
                elif surf_type == 'inner':
                    # 尝试输入是pial 从pial开始形变
                    initial_surf_path = os.path.join(
                        data_dir, subid, "surf", f"{surf_hemi}.white"
                    )
                    print("white", flush=True)
                    
                if not os.path.exists(initial_surf_path):
                    print(f"[Warning] Missing initial surface: {initial_surf_path}")
                    skipped += 1
                    continue
                v_in, f_in = nib.freesurfer.io.read_geometry(initial_surf_path)
                if v_in.size == 0 or f_in.size == 0:
                    print(f"[Warning] Empty geometry in initial surface: {initial_surf_path}")
                    skipped += 1
                    continue


                f_in = f_in.astype(np.int64).copy()
                # 转到体素空间
                v_tmp = np.ones([v_in.shape[0], 4])
                v_tmp[:, :3] = v_in
                v_in = v_tmp.dot(np.linalg.inv(brain.affine).T)[:, :3]
                # 归一化
                volume_shape = brain_arr.shape[:3]  # 取 (D, H, W)，忽略通道维度（如果有）

                v_in, f_in = process_surface(v_in, f_in, volume_shape, data_name)

                # ======================================= ground truth surface =======================================
                gt_surf = os.path.join(data_dir, subid, "surf", f"{surf_hemi}_low_signal_{surf_type}.white")
                if not os.path.exists(gt_surf):
                    print(f"[Warning] Missing GT surface: {gt_surf}")
                    skipped += 1
                    continue
                v_gt, f_gt = nib.freesurfer.io.read_geometry(gt_surf)
                if v_gt.size == 0 or f_gt.size == 0:
                    print(f"[Warning] Empty geometry in GT surface: {gt_surf}")
                    skipped += 1
                    continue

                f_gt = f_gt.astype(np.int64).copy()
                # 转到体素空间
                v_tmp = np.ones([v_gt.shape[0], 4])
                v_tmp[:, :3] = v_gt
                v_gt = v_tmp.dot(np.linalg.inv(brain.affine).T)[:, :3]
                # 归一化
                volume_shape = brain_arr.shape[:3]  # 取 (D, H, W)，忽略通道维度（如果有）
                # print(f"{subid}, v_gt[0]:{v_gt[0]}", flush=True)
                v_gt, f_gt = process_surface(v_gt, f_gt, volume_shape, data_name)
                # print(f"{subid}, norm v_gt[0]:{v_gt[0]}", flush=True)
              
            # 创建 BrainData
            braindata = BrainData(
                # volume=brain_arr,
                volume_path=mri_path,
                v_in=v_in, v_gt=v_gt,
                f_in=f_in, f_gt=f_gt
            )
            data_list.append(braindata)
            
            # 清理内存
            # del brain, brain_arr, v_in, v_gt, f_in, f_gt
            # break
        
        except Exception as e:
            print(f"[Error] Failed to load {subid}: {e}", flush=True)
            traceback.print_exc(limit=1)
            skipped += 1
            continue

    print(f"✅ Successfully loaded {len(data_list)} subjects, skipped {skipped}.", flush=True)
    dataset = BrainDataset(data_list)
    return dataset

# def load_surf_data(config, subject_list=None):
#     """
#     data_dir: the directory of your dataset
#     init_dir: the directory of created initial surfaces
#     data_name: [hcp, adni, ...]
#     data_usage: [train, valid, test]
#     surf_type: [wm, gm]
#     surf_hemi: [lh, rh]
#     n_inflate: num of iterations for WM surface inflation
#     rho: inflation scale
#     lambd: weight for Laplacian smoothing
#     """
#     """
#     Load brain MRI and surfaces for given subjects.

#     Parameters
#     ----------
#     config : object
#         Configuration object with data_dir, data_name, surf_type, surf_hemi, device, etc.
#     subject_list : list of str
#         List of subject IDs to load. If None, load all subjects in data_dir.

#     Returns
#     -------
#     dataset : BrainDataset
#     """   
#     data_dir = config.data_dir
#     data_dir = data_dir + data_usage + '/'
#     data_name = config.data_name
#     init_dir = config.init_dir + data_usage + '/'
#     surf_type = config.surf_type
#     surf_hemi = config.surf_hemi
#     device = config.device

#     n_inflate = config.n_inflate   # 2
#     rho = config.rho    # 0.002
#     lambd = config.lambd
    
#     subject_list = sorted(os.listdir(data_dir))
#     data_list = []

#     for i in tqdm(range(len(subject_list))):
#         subid = subject_list[i]
        
#         # ------- load brain MRI ------- 
#         # if data_name == 'hcp' or data_name == 'adni':
#         #     brain = nib.load(data_dir+subid+'/mri/orig.mgz')
#         #     brain_arr = brain.get_fdata()
#         #     brain_arr = (brain_arr / 255.).astype(np.float32)
#         # elif data_name == 'dhcp':
#         #     brain = nib.load(data_dir+subid+'/'+subid+'_T2w.nii.gz')
#         #     brain_arr = brain.get_fdata()
#         #     brain_arr = (brain_arr / 20).astype(np.float16)
#         # brain_arr = process_volume(brain_arr, data_name)

#         # ------- load brain MRI ------- 
#         # 每个受试者文件夹下的 mri/brain_high.nii.gz
#         if data_name == '5T':
#             mri_path = os.path.join(data_dir, subid, "mri", "brain_high.nii.gz")
#             if not os.path.exists(mri_path):
#                 print(f"[Warning] MRI file not found for subject {subid}: {mri_path}", flush=True)
#                 continue

#             brain = nib.load(mri_path)
#             brain_arr = brain.get_fdata()
#         # ------- outer surface reconstruction ------- 
#         if surf_type == 'outer':
#              # ------- load input surface ------- 
#             # inputs is the initial surface  输入初始的 低信号层外表面
#             initial_surf_path = os.path.join(data_dir, subid, "surf", f"{surf_hemi}_initial_low_signal_outer.white")
#             v_in, f_in = nib.freesurfer.io.read_geometry(initial_surf_path)
#             v_tmp = np.ones([v_in.shape[0],4])
#             v_tmp[:,:3] = v_in
#             v_in = v_tmp.dot(np.linalg.inv(brain.affine).T)[:,:3]
#             # ------- load gt surface ------- 
#             gt_surf = os.path.join(data_dir, subid, "surf", f"{surf_hemi}_low_signal_outer.white")
#             v_gt, f_gt = nib.freesurfer.io.read_geometry(gt_surf)
#             v_tmp = np.ones([v_gt.shape[0],4])
#             v_tmp[:,:3] = v_gt
#             v_gt = v_tmp.dot(np.linalg.inv(brain.affine).T)[:,:3]


#         # # ------- wm surface reconstruction ------- 
#         # if surf_type == 'wm':
#         #     # ------- load input surface ------- 
#         #     # inputs is the initial surface
#         #     mesh_in = trimesh.load(init_dir+'init_'+data_name+'_'+surf_hemi+'_'+subid+'.obj')
#         #     v_in, f_in = mesh_in.vertices, mesh_in.faces
            
#         #     # ------- load gt surface ------- 
#         #     if data_name == 'hcp':
#         #         # depends on your FreeSurfer version
#         #         v_gt, f_gt = nib.freesurfer.io.read_geometry(data_dir+subid+'/surf/'+surf_hemi+'.white.deformed')
#         #     elif data_name == 'adni':
#         #         v_gt, f_gt = nib.freesurfer.io.read_geometry(data_dir+subid+'/surf/'+surf_hemi+'.white')
#         #     elif data_name == 'dhcp':
#         #         if surf_hemi == 'lh':
#         #             surf_gt = nib.load(data_dir+subid+'/'+subid+'_left_wm.surf.gii')
#         #             v_gt, f_gt = surf_gt.agg_data('pointset'), surf_gt.agg_data('triangle')
#         #         elif surf_hemi == 'rh':
#         #             surf_gt = nib.load(data_dir+subid+'/'+subid+'_right_wm.surf.gii')
#         #             v_gt, f_gt = surf_gt.agg_data('pointset'), surf_gt.agg_data('triangle')
#         #         # apply the affine transformation provided by brain MRI nifti
#         #         v_tmp = np.ones([v_gt.shape[0],4])
#         #         v_tmp[:,:3] = v_gt
#         #         v_gt = v_tmp.dot(np.linalg.inv(brain.affine).T)[:,:3]
#         #     v_gt, f_gt = process_surface(v_gt, f_gt, data_name)
        
#         # # ------- pial surface reconstruction ------- 
#         # elif surf_type == 'gm':
#         #     # ------- load input surface ------- 
#         #     # input is wm surface
#         #     if data_name == 'hcp':
#         #         # depends on your FreeSurfer version
#         #         v_in, f_in = nib.freesurfer.io.read_geometry(data_dir+subid+'/surf/'+surf_hemi+'.white.deformed')
#         #     elif data_name == 'adni':
#         #         v_in, f_in = nib.freesurfer.io.read_geometry(data_dir+subid+'/surf/'+surf_hemi+'.white')
#         #     elif data_name == 'dhcp':
#         #         if surf_hemi == 'lh':
#         #             surf_in = nib.load(data_dir+subid+'/'+subid+'_left_wm.surf.gii')
#         #             v_in, f_in = surf_in.agg_data('pointset'), surf_in.agg_data('triangle')
#         #         elif surf_hemi == 'rh':
#         #             surf_in = nib.load(data_dir+subid+'/'+subid+'_right_wm.surf.gii')
#         #             v_in, f_in = surf_in.agg_data('pointset'), surf_in.agg_data('triangle')
#         #         v_tmp = np.ones([v_in.shape[0],4])
#         #         v_tmp[:,:3] = v_in
#         #         v_in = v_tmp.dot(np.linalg.inv(brain.affine).T)[:,:3]
#         #     v_in, f_in = process_surface(v_in, f_in, data_name)
            
#         #     # ------- inflating and smoothing ------- 
#         #     v_in = torch.Tensor(v_in).unsqueeze(0).to(device)
#         #     f_in = torch.LongTensor(f_in).unsqueeze(0).to(device)
#         #     for i in range(n_inflate):
#         #         v_in = laplacian_smooth(v_in, f_in, lambd=lambd)
#         #         n_in = compute_normal(v_in, f_in)
#         #         v_in += rho * n_in   # inflate along normal direction
#         #     v_in = v_in.cpu().numpy()[0]
#         #     f_in = f_in.cpu().numpy()[0]
            
#         #     # ------- load gt surface ------- 
#         #     if data_name == 'hcp':
#         #         v_gt, f_gt = nib.freesurfer.io.read_geometry(data_dir+subid+'/surf/'+surf_hemi+'.pial.deformed')
#         #     elif data_name == 'adni':
#         #         v_gt, f_gt = nib.freesurfer.io.read_geometry(data_dir+subid+'/surf/'+surf_hemi+'.pial')
#         #     elif data_name == 'dhcp':
#         #         if surf_hemi == 'lh':
#         #             surf_gt = nib.load(data_dir+subid+'/'+subid+'_left_pial.surf.gii')
#         #             v_gt, f_gt = surf_gt.agg_data('pointset'), surf_gt.agg_data('triangle')
#         #         elif surf_hemi == 'rh':
#         #             surf_gt = nib.load(data_dir+subid+'/'+subid+'_right_pial.surf.gii')
#         #             v_gt, f_gt = surf_gt.agg_data('pointset'), surf_gt.agg_data('triangle')
#         #         v_tmp = np.ones([v_gt.shape[0],4])
#         #         v_tmp[:,:3] = v_gt
#         #         v_gt = v_tmp.dot(np.linalg.inv(brain.affine).T)[:,:3]
#         #     v_gt, f_gt = process_surface(v_gt, f_gt, data_name)
            
#         braindata = BrainData(volume=brain_arr, v_in=v_in, v_gt=v_gt,
#                               f_in=f_in, f_gt=f_gt)
#         # add to data list
#         data_list.append(braindata)
        
#     # make dataset
#     dataset = BrainDataset(data_list)
# #     torch.cuda.empty_cache()
    
#     return dataset