import nibabel as nib
import numpy as np

# 固定路径（根据你的输入）
white_path = "/home_data/home/caoshui2024/DeepLearning_BrainMLSR/CortexODE/test/case/10004613282/surf/lh.white"
pial_path = "/home_data/home/caoshui2024/DeepLearning_BrainMLSR/CortexODE/test/case/10004613282/surf/lh.pial"
output_path = "/home_data/home/caoshui2024/DeepLearning_BrainMLSR/CortexODE/test/new_init_surf/lh.init_outer"

# 加载 FreeSurfer 表面
v_white, f_white = nib.freesurfer.read_geometry(white_path)
v_pial, f_pial = nib.freesurfer.read_geometry(pial_path)

# 验证顶点和面片是否一致（FreeSurfer 默认保证这一点）
assert v_white.shape == v_pial.shape, "顶点数量不一致！"
assert np.array_equal(f_white, f_pial), "面片拓扑不一致！"

# 计算新表面：从 pial 向 white 方向走 54% 的厚度
ratio_from_pial = 0.54
v_new = v_pial + ratio_from_pial * (v_white - v_pial)  # 等价于线性插值

# 保存新表面（复用原有面片）
nib.freesurfer.write_geometry(output_path, v_new, f_white)

print(f"✅ 新表面已保存至: {output_path}")
print(f"   插值比例（从 pial 到 white）: {ratio_from_pial:.2f}")
print(f"   等效从 white 出发的比例: {1 - ratio_from_pial:.2f}")