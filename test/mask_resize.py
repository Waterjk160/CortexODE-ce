import SimpleITK as sitk

def resize_to_reference(input_path, output_path, reference_path, is_mask=False):
    """
    将图像或 mask 重采样，使其对齐参考图像（尺寸、origin、方向、spacing）。

    参数:
        input_path : str
            输入 nii.gz 文件路径
        output_path : str
            输出 nii.gz 文件路径
        reference_path : str
            参考图像路径，用于对齐
        is_mask : bool
            True表示输入为mask（二值或标签），使用最近邻插值；
            False表示MRI图像，使用线性插值
    """
    # 读取输入和参考图像
    image = sitk.ReadImage(input_path)
    reference = sitk.ReadImage(reference_path)

    # 设置重采样器
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)  # 对齐参考图像
    resampler.SetTransform(sitk.Transform())  # 不使用额外变换

    if is_mask:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)  # mask 用最近邻
    else:
        resampler.SetInterpolator(sitk.sitkLinear)           # MRI 用线性插值

    # 执行重采样
    resampled = resampler.Execute(image)

    # 保存
    sitk.WriteImage(resampled, output_path)
    print(f"重采样完成: {output_path}, 已对齐参考图像 {reference_path}")
    

# -------------------- 测试 --------------------
input_file = '/home_data/home/caoshui2024/DeepLearning_BrainMLSR/CortexODE/test_code/rh.correct.nii.gz'
output_file = '/home_data/home/caoshui2024/DeepLearning_BrainMLSR/CortexODE/test_code/rh.correct_high.nii.gz'
reference_file = '/home_data/home/caoshui2024/DeepLearning_BrainMLSR/CortexODE/test_code/brain_high.nii.gz'

resize_to_reference(input_file, output_file, reference_file, is_mask=True)
