import numpy as np
import nibabel as nib

# -------------------------------
# 输入参数
# -------------------------------
mri_path = "/home_data/home/caoshui2024/DeepLearning_BrainMLSR/CortexODE/test/case/10004613282/mri/brain_high.nii.gz"
norm_coord = np.array([[ 0.0697, -0.0549,  0.4220]])  # shape (1,3)
data_name = '5T'

# -------------------------------
# 1. 读取 MRI
# -------------------------------
img = nib.load(mri_path)
vol = img.get_fdata()
D, H, W = vol.shape
volume_shape = (D, H, W)
print("MRI shape (D,H,W):", volume_shape)

# -------------------------------
# 2. 反归一化到体素坐标
# -------------------------------
def process_surface_inverse(v, volume_shape, data_name='5T'):
    D, H, W = volume_shape
    norm_scale = np.array([W - 1, H - 1, D - 1])  # (W,H,D)
    if data_name == '5T':
        # [-1,1] -> voxel coordinates
        v_voxel = (v + 1) * norm_scale / 2
        return v_voxel
    else:
        raise ValueError("data_name should be '5T'")

voxel_coord = process_surface_inverse(norm_coord, volume_shape, data_name=data_name)
print("反归一化体素坐标:", voxel_coord)
voxel_coord =  np.array([[111.1880, 268.2704,  58.2326]])
print("反归一化体素坐标:", voxel_coord)
# -------------------------------
# 3. 三线性插值
# -------------------------------
def trilinear_interpolation(vol, coord):
    """
    vol: 3D numpy array (D,H,W)
    coord: (N,3) array of voxel coordinates in (z,y,x) order
    """
    z, y, x = coord[:,0], coord[:,1], coord[:,2]

    z0 = np.floor(z).astype(int)
    z1 = z0 + 1
    y0 = np.floor(y).astype(int)
    y1 = y0 + 1
    x0 = np.floor(x).astype(int)
    x1 = x0 + 1

    # clip to valid range
    z0 = np.clip(z0, 0, vol.shape[0]-1)
    z1 = np.clip(z1, 0, vol.shape[0]-1)
    y0 = np.clip(y0, 0, vol.shape[1]-1)
    y1 = np.clip(y1, 0, vol.shape[1]-1)
    x0 = np.clip(x0, 0, vol.shape[2]-1)
    x1 = np.clip(x1, 0, vol.shape[2]-1)

    xd = x - x0
    yd = y - y0
    zd = z - z0

    c000 = vol[z0, y0, x0]
    c001 = vol[z0, y0, x1]
    c010 = vol[z0, y1, x0]
    c011 = vol[z0, y1, x1]
    c100 = vol[z1, y0, x0]
    c101 = vol[z1, y0, x1]
    c110 = vol[z1, y1, x0]
    c111 = vol[z1, y1, x1]

    c00 = c000*(1-xd) + c001*xd
    c01 = c010*(1-xd) + c011*xd
    c10 = c100*(1-xd) + c101*xd
    c11 = c110*(1-xd) + c111*xd

    c0 = c00*(1-yd) + c01*yd
    c1 = c10*(1-yd) + c11*yd

    c = c0*(1-zd) + c1*zd
    return c

voxel_value = trilinear_interpolation(vol, voxel_coord)
print(f"对应体素值 (trilinear): {voxel_value}")
