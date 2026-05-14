import torch
from torch.utils.data import Dataset
# 根据你的项目结构导入 Scene 类
# 若 scene.py 在 environment 目录下，需确保 environment 是包（有 __init__.py）
from environment.scene import Scene  

class SceneDataset(Dataset):
    """
    适配 Scene 类的 PyTorch Dataset，用于分批加载测试场景
    """
    def __init__(self, scenes, filter_node_type: str = None):
        """
        初始化数据集
        :param scenes: list of Scene 实例（来自 env.scenes）
        :param filter_node_type: 可选，仅保留包含指定节点类型的场景（如 "VEHICLE"）
        """
        # 可选：过滤场景（按需启用）
        if filter_node_type is not None:
            self.scenes = [
                scene for scene in scenes 
                if any(node.type == filter_node_type for node in scene.nodes)
            ]
        else:
            self.scenes = scenes
        
        # 验证输入合法性
        assert len(self.scenes) > 0, "场景列表为空！"
        assert all(isinstance(s, Scene) for s in self.scenes), "所有元素必须是 Scene 实例！"

    def __len__(self) -> int:
        """返回场景总数"""
        return len(self.scenes)

    def __getitem__(self, idx: int) -> Scene:
        """
        获取单个场景
        :param idx: 场景索引
        :return: Scene 实例（自定义对象，无需tensor化）
        """
        if idx < 0 or idx >= len(self.scenes):
            raise IndexError(f"场景索引 {idx} 超出范围（总数：{len(self.scenes)}）")
        return self.scenes[idx]

# ====================== 配套的 collate_fn（必须） ======================
def scene_collate_fn(batch):
    """
    自定义批次拼接函数，适配 Scene 类（避免默认 collate_fn 报错）
    :param batch: list of Scene 实例（由 __getitem__ 返回）
    :return: 直接返回batch（list形式，保持Scene实例不变）
    """
    # 验证batch内元素类型
    assert all(isinstance(s, Scene) for s in batch), "Batch 内必须全是 Scene 实例！"
    return batch

# ====================== 可选：场景采样器（按需使用） ======================
class SceneSampler(torch.utils.data.Sampler):
    """
    自定义采样器，确保每个批次的场景时长/节点数相对均匀（减少显存波动）
    """
    def __init__(self, dataset: SceneDataset, batch_size: int):
        self.dataset = dataset
        self.batch_size = batch_size
        # 按场景时长排序（可选：也可按节点数排序）
        self.scene_indices = sorted(
            range(len(dataset)),
            key=lambda i: dataset.scenes[i].duration()
        )

    def __iter__(self):
        """按批次返回场景索引（按时长排序，减少显存波动）"""
        for i in range(0, len(self.scene_indices), self.batch_size):
            yield self.scene_indices[i:i + self.batch_size]

    def __len__(self):
        """返回批次数"""
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size