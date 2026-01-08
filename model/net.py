import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# segmentation U-Net
class Unet(nn.Module):
    def __init__(self, c_in=1, c_out=2):
        super(Unet, self).__init__()

        self.conv1 = nn.Conv3d(in_channels=c_in, out_channels=16, kernel_size=3,
                               stride=1, padding=1)
        self.conv2 = nn.Conv3d(in_channels=16, out_channels=32, kernel_size=3,
                               stride=2, padding=1)
        self.conv3 = nn.Conv3d(in_channels=32, out_channels=64, kernel_size=3,
                               stride=2, padding=1)
        self.conv4 = nn.Conv3d(in_channels=64, out_channels=128, kernel_size=3,
                               stride=2, padding=1)
        self.conv5 = nn.Conv3d(in_channels=128, out_channels=128, kernel_size=3,
                               stride=2, padding=1)

        self.deconv4 = nn.Conv3d(in_channels=256, out_channels=64, kernel_size=3,
                               stride=1, padding=1)
        self.deconv3 = nn.Conv3d(in_channels=128, out_channels=32, kernel_size=3,
                               stride=1, padding=1)
        self.deconv2 = nn.Conv3d(in_channels=64, out_channels=16, kernel_size=3,
                               stride=1, padding=1)
        self.deconv1 = nn.Conv3d(in_channels=32, out_channels=16, kernel_size=3,
                               stride=1, padding=1)
        
        self.lastconv1 = nn.Conv3d(in_channels=16, out_channels=16, kernel_size=3,
                                   stride=1, padding=1)
        self.lastconv2 = nn.Conv3d(in_channels=16, out_channels=c_out, kernel_size=3,
                                   stride=1, padding=1)
        self.up = nn.Upsample(scale_factor=2, mode='trilinear')
        
    def forward(self, x):

        x1 = F.leaky_relu(self.conv1(x), 0.2)
        x2 = F.leaky_relu(self.conv2(x1), 0.2)
        x3 = F.leaky_relu(self.conv3(x2), 0.2)
        x4 = F.leaky_relu(self.conv4(x3), 0.2)
        x  = F.leaky_relu(self.conv5(x4), 0.2)
        x  = self.up(x)
        
        x = torch.cat([x, x4], dim=1)
        x = F.leaky_relu(self.deconv4(x), 0.2)
        x = self.up(x)
        
        x = torch.cat([x, x3], dim=1)
        x = F.leaky_relu(self.deconv3(x), 0.2)
        x = self.up(x)
        
        x = torch.cat([x, x2], dim=1)
        x = F.leaky_relu(self.deconv2(x), 0.2)
        x = self.up(x)
        
        x = torch.cat([x, x1], dim=1)
        x = F.leaky_relu(self.deconv1(x), 0.2)

        x = F.leaky_relu(self.lastconv1(x), 0.2)
        x = self.lastconv2(x)

        return x


class CortexODE(nn.Module):
    """
    The deformation network of CortexODE model.

    dim_in: input dimension
    dim_h (C): hidden dimension
    kernel_size (K): size of convolutional kernels
    n_scale (Q): number of scales of the multi-scale input
    """
    
    def __init__(self, dim_in=3,
                       dim_h=128,
                       kernel_size=5,
                       n_scale=3):
        
        super(CortexODE, self).__init__()


        C = dim_h        # hidden dimension
        K = kernel_size  # kernel size
        Q = n_scale      # number of scales
        
        self.C = C
        self.K = K
        self.Q = Q

        # FC layers
        self.fc1 = nn.Linear(dim_in, C)
        self.fc2 = nn.Linear(C*2, C*4)
        self.fc3 = nn.Linear(C*4, C*2)
        self.fc4 = nn.Linear(C*2, dim_in)
        
        # local convolution
        self.localconv = nn.Conv3d(Q, C, (K, K, K))
        self.localfc = nn.Linear(C, C)
        
        # for cube sampling
        self.initialized = False
        grid = np.linspace(-K//2, K//2, K)
        grid_3d = np.stack(np.meshgrid(grid, grid, grid), axis=0).transpose(2,1,3,0)
        self.x_shift = torch.Tensor(grid_3d.copy()).view(-1,3)
        self.cubes = torch.zeros([1, self.Q, self.K, self.K, self.K])

    def _initialize(self, V):
        # initialize coordinates shift and cubes
        self.x_shift = self.x_shift.to(V.device)
        self.cubes = self.cubes.to(V.device)
        self.initialized = True
        
    def set_data(self, x, V):
        # x: coordinats
        # V: input brain MRI volume
        if not self.initialized:
            self._initialize(V)
            
        # set the shape of the volume
        D1,D2,D3 = V[0,0].shape
        D = max([D1,D2,D3])
        # rescale for grid sampling
        self.rescale = torch.Tensor([D3/D, D2/D, D1/D]).to(V.device)
        # cs
        # self.rescale = torch.Tensor([D1/D, D2/D, D3/D]).to(V.device)

        self.D = D

        self.m = x.shape[1]    # number of points
        self.neighbors = self.cubes.repeat(self.m,1,1,1,1)    # repeat m cubes
        
        # set multi-scale volume
        self.Vq = [V]
        for q in range(1, self.Q):
            # iteratively downsampling
            self.Vq.append(F.avg_pool3d(self.Vq[-1], 2))


    def forward(self, t, x):
        
        # local feature
        z_local = self.cube_sampling(x)
        # print("cube_sampling stats:",
        #     float(z_local.min()), float(z_local.max()), float(z_local.mean()))    
        z_local = self.localconv(z_local)
        z_local = z_local.view(-1, self.m, self.C)
        z_local = self.localfc(z_local)
        
        # point feature
        z_point = F.leaky_relu(self.fc1(x), 0.2)
        
        # feature fusion
        z = torch.cat([z_point, z_local], 2)
        z = F.leaky_relu(self.fc2(z), 0.2)
        z = F.leaky_relu(self.fc3(z), 0.2)
        dx = self.fc4(z)
        # === 修改部分 ===
        # print("first point dx:", dx[0, 0, :])
        # dx = dx * 0.1                  # ② 全部缩放 0.1
        # print("first point dx:", dx[0, 0, :])
        # =================

        # print('dx shape:', dx.shape())
        # print('dx max/min/mean:', dx.abs().max().item(), dx.min().item(), dx.mean().item(), flush=True)
        # caoshui
        # 🔥 关键：限制最大速度
        # # max_velocity = 0.005  # 归一化空间单位/每单位时间
        # # dx = torch.tanh(dx) * max_velocity
        # # 🔥 用 soft scaling factor 限制最大速度，同时保持梯度
        # max_velocity = 0.00
        # dx = dx / (1 + dx.abs()) * max_velocity
        # print('torch dx max/min/mean:', dx.abs().max().item(), dx.min().item(), dx.mean().item())
        return dx
    
    # def cube_sampling(self, x):
    #     # x: coordinates
    #     with torch.no_grad():
    #         for q in range(self.Q):
    #             print(f"x shape:{x.shape}")
    #             # make sure the cubes have the same size
    #             xq = x.unsqueeze(-2) + self.x_shift / self.D * 2 * (2**q)
                
    #             xq = xq.contiguous().view(1,-1,3).unsqueeze(-2).unsqueeze(-2)
    #             xq = xq / self.rescale  # rescale the coordinates
    #             # 🔥 打印 grid_sample 的坐标范围
    #             print(f"xq shape:{xq.shape}")
    #             # sample the q-th cube
    #             vq = F.grid_sample(self.Vq[q], xq, mode='bilinear', padding_mode='border', align_corners=True)
    #             print(f"vq shape:{vq.shape}")
    #             print(f"[vq[{q}] stats] min={vq.min().item():.3f}, max={vq.max().item():.3f}, mean={vq.mean().item():.3f}")
    #             # update the cubes
    #             self.neighbors[:,q] = vq[0,0].view(self.m, self.K, self.K, self.K)
    #             # print("neighbors stats:", 
    #             #     self.neighbors.min().item(), 
    #             #     self.neighbors.max().item(), 
    #             #     self.neighbors.mean().item())
    #     return self.neighbors.clone()   

    
    # def cube_sampling(self, x):
    #     # x: coordinates
    #     with torch.no_grad():
    #         for q in range(self.Q):
    #             print(f"x shape:{x.shape}")
    #             # make sure the cubes have the same size
    #             xq = x.unsqueeze(-2) + self.x_shift / self.D * 2 * (2**q)
                
    #             xq = xq.contiguous().view(1,-1,3).unsqueeze(-2).unsqueeze(-2)
    #             xq = xq / self.rescale  # rescale the coordinates
    #             # 🔥 打印 grid_sample 的坐标范围
    #             print(f"xq shape:{xq.shape}")
    #             x_grid = x.unsqueeze(-2).unsqueeze(-2)  # [1,N,1,1,3]
    #             print(f"x_grid shape:{x_grid.shape}")
    #             print(f"self.Vq[q] shape:{self.Vq[q].shape}")
    #             # sample the q-th cube
    #             vq = F.grid_sample(self.Vq[q], x_grid, mode='bilinear', padding_mode='border', align_corners=True)
    #             print(f"vq shape:{vq.shape}")
    #             print(f"[vq[{q}] stats] min={vq.min().item():.3f}, max={vq.max().item():.3f}, mean={vq.mean().item():.3f}")
    #             # update the cubes
    #             self.neighbors[:,q] = vq[0,0].view(self.m, self.K, self.K, self.K)
    #             # print("neighbors stats:", 
    #             #     self.neighbors.min().item(), 
    #             #     self.neighbors.max().item(), 
    #             #     self.neighbors.mean().item())
    #     return self.neighbors.clone()   

    def trilinear_sample(self, volume, coords):
        """
        volume: [1, 1, D, H, W]
        coords: [1, N, 1, 1, 3]  (voxel coordinates, not normalized)
        return: [1, 1, N, 1, 1]
        """
        B, C, D, H, W = volume.shape
        _, N, _, _, _ = coords.shape

        # ---- flatten coords ----
        coords = coords.view(1, N, 3)   # [1,N,3]

        # coords[...,0], coords[...,1], coords[...,2] are already voxel x,y,z
        # x = coords[..., 0]
        # y = coords[..., 1]
        # z = coords[..., 2]
        # 这才是对的！！
        z = coords[..., 0]
        y = coords[..., 1]
        x = coords[..., 2]

        # floor & ceil
        x0 = x.floor().long().clamp(0, W - 1)
        x1 = (x0 + 1).clamp(0, W - 1)

        y0 = y.floor().long().clamp(0, H - 1)
        y1 = (y0 + 1).clamp(0, H - 1)

        z0 = z.floor().long().clamp(0, D - 1)
        z1 = (z0 + 1).clamp(0, D - 1)

        # weights
        wx = x - x0.float()
        wy = y - y0.float()
        wz = z - z0.float()

        vol = volume[0, 0]  # [D, H, W]

        # 8 corners
        c000 = vol[z0, y0, x0]
        c001 = vol[z0, y0, x1]
        c010 = vol[z0, y1, x0]
        c011 = vol[z0, y1, x1]
        c100 = vol[z1, y0, x0]
        c101 = vol[z1, y0, x1]
        c110 = vol[z1, y1, x0]
        c111 = vol[z1, y1, x1]

        # trilinear interpolation
        c00 = c000 * (1 - wx) + c001 * wx
        c01 = c010 * (1 - wx) + c011 * wx
        c10 = c100 * (1 - wx) + c101 * wx
        c11 = c110 * (1 - wx) + c111 * wx

        c0 = c00 * (1 - wy) + c01 * wy
        c1 = c10 * (1 - wy) + c11 * wy

        c = c0 * (1 - wz) + c1 * wz  # [N]

        return c.view(1, 1, N, 1, 1)


    # def cube_sampling(self, x):
    #     # x: coordinates
    #     with torch.no_grad():
    #         for q in range(self.Q):
    #             # print(f"x shape:{x.shape}")
    #             # make sure the cubes have the same size
    #             # xq = x.unsqueeze(-2) + self.x_shift / self.D * 2 * (2**q)
    #             xq = x.unsqueeze(-2) + self.x_shift * (2**q)
    #             xq = xq.contiguous().view(1,-1,3).unsqueeze(-2).unsqueeze(-2)
    #             # xq = xq / self.rescale  # rescale the coordinates
    #             # 🔥 打印 grid_sample 的坐标范围
    #             # print(f"xq shape:{xq.shape}")
    #             # x_grid = x.unsqueeze(-2).unsqueeze(-2)  # [1,N,1,1,3]
    #             # print(f"x_grid shape:{x_grid.shape}")
    #             # sample the q-th cube
    #             # vq = F.grid_sample(self.Vq[q], x_grid, mode='bilinear', padding_mode='border', align_corners=True)
    #             vq = self.trilinear_sample(self.Vq[q], xq)
    #             # print(f"vq shape:{vq.shape}")
    #             # print(f"[vq[{q}] stats] min={vq.min().item():.3f}, max={vq.max().item():.3f}, mean={vq.mean().item():.3f}")
    #             # update the cubes
    #             self.neighbors[:,q] = vq[0,0].view(self.m, self.K, self.K, self.K)
    #             # print("neighbors stats:", 
    #             #     self.neighbors.min().item(), 
    #             #     self.neighbors.max().item(), 
    #             #     self.neighbors.mean().item())
    #     return self.neighbors.clone()   
    

    def cube_sampling(self, x):
        # x: [1, N, 3], normalized coordinates in [-1, 1]
        with torch.no_grad():
            B, N, _ = x.shape
            # 获取原始 volume 的空间尺寸（第0层未下采样）
            D_orig, H_orig, W_orig = self.Vq[0].shape[2:]  # 注意：Vq[q] 形状为 [1, C, D, H, W]

            # Step 1: 将归一化坐标 x ∈ [-1,1] 转换为体素坐标（连续，非整数）
            # 注意：grid_sample 的 align_corners=True 对应:
            #   voxel index i ∈ [0, S-1] ↔ normalized coord = -1 + 2*i/(S-1)
            # 所以逆变换为: i = (x_norm + 1) * (S - 1) / 2
            x_vox = torch.stack([
                (x[..., 0] + 1) * (W_orig - 1) / 2,   # x -> width index
                (x[..., 1] + 1) * (H_orig - 1) / 2,   # y -> height index
                (x[..., 2] + 1) * (D_orig - 1) / 2    # z -> depth index
            ], dim=-1)  # [1, N, 3]

            for q in range(self.Q):
                scale = 2 ** q
                # Step 2: 在体素空间中添加局部偏移（单位：voxel）
                # self.x_shift: [K^3, 3]，已经是 voxel 单位
                xq_vox = x_vox.unsqueeze(-2) + self.x_shift.to(x.device) * scale  # [1, N, K^3, 3]

                # Step 3: reshape 为适合 trilinear_sample 的格式
                xq_flat = xq_vox.view(1, -1, 3).unsqueeze(-2).unsqueeze(-2)  # [1, N*K^3, 1, 1, 3]

                # Step 4: 采样 —— 注意：trilinear_sample 必须接收体素坐标！
                vq = self.trilinear_sample(self.Vq[q], xq_flat)  # [1, 1, N*K^3, 1, 1]

                # Step 5: reshape 回邻居立方体
                self.neighbors[:, q] = vq[0, 0].view(N, self.K, self.K, self.K)

        return self.neighbors.clone()