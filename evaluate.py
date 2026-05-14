import sys
import os
import transformers

import dill
import json
import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from dataclasses import dataclass, field

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 使用单卡
sys.path.append("../../master")
from typing import Dict, Optional, Sequence, List

from model.model_registrar import ModelRegistrar
from model.trajectron import Trajectron
import evaluation
import utils
from scipy.interpolate import RectBivariateSpline
from environment.scene import Scene

# ========== 图像特征相关导入 ==========
from PIL import Image
from vision_encoder import build_vision_tower
from nuscenes.nuscenes import NuScenes

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="/public/home/liuwx/ad/master/MobileVLM_V2-1.7B")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    mm_vision_select_layer: Optional[int] = field(default=-1)
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default='linear')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_vision_tower: Optional[str] = field(default="/public/home/liuwx/ad/master/clip-vit-large-patch14-336")
    mm_vision_select_feature: Optional[str] = field(default="patch")
    vision_tower_type: Optional[str] = field(default='clip')
    task_name: str = field(default='llm')
    train_agent: bool = field(default=False)
    no_loading_pretrained_llm: bool = field(default=False)

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    remove_unused_columns: bool = field(default=False)
    freeze_mm_mlp_adapter: bool = field(default=False)
    mpt_attn_impl: Optional[str] = field(default="triton")
    model_max_length: int = field(default=512)
    double_quant: bool = field(default=True)
    quant_type: str = field(default="nf4")
    bits: int = field(default=32)
    lora_enable: bool = False
    lora_r: int = 64
    mobilevlm_bits : int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)

# 固定随机种子
seed = 0
np.random.seed(seed)
torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# 命令行参数解析
parser = argparse.ArgumentParser()
parser.add_argument("--model", help="model full path", type=str)
parser.add_argument("--checkpoint", help="model checkpoint to evaluate", type=int)
parser.add_argument("--data", help="full path to data file", type=str)
parser.add_argument("--output_path", help="path to output csv file", type=str)
parser.add_argument("--output_tag", help="name tag for output file", type=str)
parser.add_argument("--node_type", help="node type to evaluate", type=str)
parser.add_argument("--prediction_horizon", nargs='+', help="prediction horizon", type=int, default=None)
parser.add_argument("--batch_size", help="batch size for scene processing", type=int, default=8)
parser.add_argument("--num_samples_full", help="num samples for full evaluation", type=int, default=2000)
args = parser.parse_args()

# 辅助函数
@torch.no_grad()
def compute_road_violations(predicted_trajs, map, channel):
    obs_map = 1 - map.data[..., channel, :, :] / 255
    interp_obs_map = RectBivariateSpline(range(obs_map.shape[0]),
                                         range(obs_map.shape[1]),
                                         obs_map,
                                         kx=1, ky=1)
    old_shape = predicted_trajs.shape
    pred_trajs_map = map.to_map_points(predicted_trajs.reshape((-1, 2)))
    traj_obs_values = interp_obs_map(pred_trajs_map[:, 0], pred_trajs_map[:, 1], grid=False)
    traj_obs_values = traj_obs_values.reshape((old_shape[0], old_shape[1], old_shape[2]))
    num_viol_trajs = np.sum(traj_obs_values.max(axis=2) > 0, dtype=float)
    return num_viol_trajs
@torch.no_grad()
def print_gpu_memory(tag):
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024 / 1024 / 1024
        reserved = torch.cuda.memory_reserved() / 1024 / 1024 / 1024
        print(f"\n[{tag}] GPU显存 - 已分配：{allocated:.2f}GB，预留：{reserved:.2f}GB")

# SceneDataset定义
class SceneDataset(Dataset):
    def __init__(self, scenes, filter_node_type=None):
        if filter_node_type is not None:
            self.scenes = [
                scene for scene in scenes 
                if any(node.type == filter_node_type for node in scene.nodes)
            ]
        else:
            self.scenes = scenes
        assert len(self.scenes) > 0, "No valid scenes found!"
        assert all(isinstance(s, Scene) for s in self.scenes), "All elements must be Scene instances!"

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.scenes):
            raise IndexError(f"Index {idx} out of range (total: {len(self.scenes)})")
        return self.scenes[idx]

def scene_collate_fn(batch):
    assert all(isinstance(s, Scene) for s in batch), "Batch must contain only Scene instances!"
    return batch


@torch.no_grad()
def load_model(model_dir, env, ts=None, device=None,node_type=None):
    conf_path = os.path.join(model_dir, 'config.json')
    if not os.path.exists(conf_path):
        conf_path = os.path.join(model_dir, 'conf.json')
    with open(conf_path, 'r') as f:
        hyperparams = json.load(f)
    
    model_registrar = ModelRegistrar(model_dir, device=device)
    
    llm_model_args = ModelArguments(
        model_name_or_path=hyperparams['mobilevlm_model_path'],
        version=hyperparams['mobilevlm_version'],
        freeze_backbone=False,
        tune_mm_mlp_adapter=False,
        mm_vision_tower=hyperparams.get('mm_vision_tower', "/public/home/liuwx/ad/master/clip-vit-large-patch14-336"),
        mm_vision_select_layer=-1,
        mm_vision_select_feature="patch",
        vision_tower_type="clip",
        no_loading_pretrained_llm=False
    )
    
    llm_training_args = TrainingArguments(
        output_dir=os.path.join(model_dir, 'mobilevlm_checkpoints'),
        per_device_train_batch_size=hyperparams.get('batch_size', 8),
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        num_train_epochs=hyperparams.get('train_epochs', 10),
        bits=hyperparams.get('mobilevlm_bits', 32),
        lora_enable=hyperparams.get('mobilevlm_lora_enable', False),
        model_max_length=512
    )
    
    model_registrar.register_mobilevlm(llm_model_args, llm_training_args)
    print("✅ MobileVLM 已成功注册到 ModelRegistrar")
    
    if ts is None:
        checkpoints = [f for f in os.listdir(model_dir) if f.startswith('model_registrar-')]
        if not checkpoints:
            raise FileNotFoundError(f"No model checkpoints found in {model_dir}")
        ts = max([int(f.split('-')[1].split('.')[0]) for f in checkpoints])
    model_registrar.load_models(ts)
    
    trajectron = Trajectron(model_registrar, hyperparams, None, model_registrar.device)
    trajectron.set_environment(env, node_type_filter=node_type)
    
    return trajectron, hyperparams


# ==================== 主评估函数 ====================# ==================== 主评估函数 ====================
@torch.no_grad()
def evaluate(args):
    # 初始化显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ========== 加载图像映射和预计算场景特征 ==========
    first_images_json_path = "/public/home/liuwx/json_file/test_mini.json"  # 请修改为实际路径
    with open(first_images_json_path, 'r') as f:
        scene_first_images = json.load(f)
    print(f"已加载场景第一帧图像映射，共 {len(scene_first_images)} 个场景。")

    # 初始化 CLIP 视觉编码器
    llm_model_args = ModelArguments()
    vision_tower = build_vision_tower(llm_model_args, delay_load=False)
    vision_tower = vision_tower.to(device)
    print(f"✅ 成功加载 CLIPVisionTower：隐藏层维度 {vision_tower.hidden_size}")

    CAMERA_NAMES = [
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
        'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'
    ]

    nusc_root = "/public/home/liuwx/ad/experiments/nuScenes/v1.0-mini"
    nusc = NuScenes(version='v1.0-mini', dataroot=nusc_root, verbose=False)
    scene_fused_feat_cache = {}
    print("开始预计算场景视觉特征...")
    for scene_id_str, cam_images in scene_first_images.items():
        scene_id = int(scene_id_str)
        image_features = []
        for cam_name in CAMERA_NAMES:
            filename = cam_images.get(cam_name)
            if filename is None:
                image_features.append(torch.zeros(vision_tower.hidden_size, device=device))
                continue
            img_path = os.path.join(nusc.dataroot, 'samples', cam_name, filename)
            try:
                image = Image.open(img_path).convert('RGB')
                image_input = vision_tower.image_processor(images=image, return_tensors="pt")['pixel_values'].to(device)
                with torch.no_grad():
                    img_feat = vision_tower(image_input)
                img_feat = torch.mean(img_feat, dim=1).squeeze(0)
                image_features.append(img_feat)
            except Exception as e:
                print(f"⚠️ 加载图像失败 {img_path}: {e}")
                image_features.append(torch.zeros(vision_tower.hidden_size, device=device))
        fused_feat = torch.stack(image_features, dim=0).mean(dim=0)
        scene_fused_feat_cache[scene_id] = fused_feat.cpu()
    print(f"✅ 场景特征预计算完成，共 {len(scene_fused_feat_cache)} 个场景。")
    for sid in scene_fused_feat_cache:
        scene_fused_feat_cache[sid] = scene_fused_feat_cache[sid].to(device)

    # 加载环境数据
    with open(args.data, 'rb') as f:
        env = dill.load(f, encoding='latin1')

    # 加载模型
    eval_stg, hyperparams = load_model(args.model, env, ts=args.checkpoint, device=device,node_type=args.node_type)
    for node_type, model in eval_stg.node_models_dict.items():
        model.freeze_llm = True

    print("map_encoder output_size:", hyperparams.get('map_encoder', {}).get(args.node_type, {}).get('output_size'))
    
    for node_type in eval_stg.node_models_dict:
        model = eval_stg.node_models_dict[node_type]
        if hasattr(model, '_mobilevlm_forward'):
            original_forward = model._mobilevlm_forward
            def patched_forward(self, node_encoding, raw_states=None, **kwargs):
                # node_encoding 已在 GPU 上，确保模型也在 GPU
                # 如果模型之前被移到 CPU，这里再移回 GPU
                if hasattr(self, 'mobilevlm_model'):
                    self.mobilevlm_model = self.mobilevlm_model.to(node_encoding.device)
                if hasattr(self, 'llm_proj') and self.llm_proj is not None:
                    self.llm_proj = self.llm_proj.to(node_encoding.device)

                # 分批处理参数：每批最多处理多少个样本
                batch_size = node_encoding.shape[0]
                micro_batch = 16  # 可根据显存调整，越小越省显存
                outputs = []
                for i in range(0, batch_size, micro_batch):
                    batch_enc = node_encoding[i:i+micro_batch]
                    with torch.no_grad():
                        out = original_forward(batch_enc, raw_states=raw_states, **kwargs)
                    outputs.append(out)
                    # 可选：清理临时显存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                return torch.cat(outputs, dim=0)
            model._mobilevlm_forward = patched_forward.__get__(model, type(model))
    print("✅ MobileVLM 分批处理补丁已应用，micro_batch = 16（可调整）")
    # 覆盖注意力半径
    if 'override_attention_radius' in hyperparams:
        for attention_radius_override in hyperparams['override_attention_radius']:
            node_type1, node_type2, attention_radius = attention_radius_override.split(' ')
            env.attention_radius[(node_type1, node_type2)] = float(attention_radius)

    # 初始化场景数据集
    scenes = env.scenes
    scene_dataset = SceneDataset(scenes=scenes, filter_node_type=args.node_type)
    scene_loader = DataLoader(
        dataset=scene_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=scene_collate_fn,
        num_workers=0,
        pin_memory=False
    )

    # 分批预处理场景图
    print("\n-- Preparing Node Graph (batch processing)")
    for batch_scenes in tqdm(scene_loader):
        for scene in batch_scenes:
            scene.calculate_scene_graph(env.attention_radius,
                                        hyperparams['edge_addition_filter'],
                                        hyperparams['edge_removal_filter'])
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print_gpu_memory("场景图预处理完成")



    # 逐预测步长评估
    for ph in args.prediction_horizon:
        print(f"\n========== Prediction Horizon: {ph} ==========")
        max_hl = hyperparams['maximum_history_length']

        with torch.no_grad():
            # GMM Z Mode
            eval_ade_ml = np.array([])
            eval_fde_ml = np.array([])
            print("-- Evaluating GMM Z Mode (Most Likely)")
            
            for batch_scenes in tqdm(scene_loader):
                for scene in batch_scenes:
                    scene_id = int(scene.name)
                    img_feat = scene_fused_feat_cache.get(scene_id)
                    if img_feat is None:
                        img_feat = torch.zeros(vision_tower.hidden_size, device=device)
                        print('meiyongtuxiang')
                    
                    timesteps = np.arange(scene.timesteps)

                    predictions = eval_stg.predict(scene,
                                                   timesteps=timesteps,
                                                   ph=ph,
                                                   num_samples=1,
                                                   min_future_timesteps=8,
                                                   z_mode=True,
                                                   gmm_mode=True,
                                                   full_dist=False,
                                                   img_encodings=img_feat)
                    
                    batch_error_dict = evaluation.compute_batch_statistics(predictions,
                                                                           scene.dt,
                                                                           max_hl=max_hl,
                                                                           ph=ph,
                                                                           node_type_enum=env.NodeType,
                                                                           map=None,
                                                                           prune_ph_to_future=False,
                                                                           kde=False)
                    eval_ade_ml = np.hstack((eval_ade_ml, batch_error_dict[args.node_type]['ade']))
                    eval_fde_ml = np.hstack((eval_fde_ml, batch_error_dict[args.node_type]['fde']))
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            os.makedirs(args.output_path, exist_ok=True)
            print(f"GMM Z Mode - FDE Mean: {np.mean(eval_fde_ml):.4f}")
            pd.DataFrame({'value': eval_ade_ml, 'metric': 'ade', 'type': 'ml'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_ade_most_likely_z.csv"), index=False)
            pd.DataFrame({'value': eval_fde_ml, 'metric': 'fde', 'type': 'ml'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_fde_most_likely_z.csv"), index=False)
            print_gpu_memory("GMM Z Mode评估完成")

            # Full Mode (分批采样)
            eval_ade_full = []
            eval_fde_full = []
            eval_kde_full = []
            eval_road_viols_full = []
            print("-- Evaluating Full Mode (batch sampling)")

            # 定义每个子批次的采样数
            batch_samples = 200  # 根据显存调整
            num_batches = args.num_samples_full // batch_samples
            remainder = args.num_samples_full % batch_samples
            if remainder > 0:
                num_batches += 1

            for batch_scenes in tqdm(scene_loader):
                for scene in batch_scenes:
                    scene_id = int(scene.name)
                    img_feat = scene_fused_feat_cache.get(scene_id)
                    if img_feat is None:
                        img_feat = torch.zeros(vision_tower.hidden_size, device=device)

                    
                    timesteps = np.arange(scene.timesteps)

                    # 对于该场景，分批次生成轨迹
                    all_predictions = {}  # 用于合并同一场景所有批次的预测结果
                    for batch_idx in range(num_batches):
                        current_samples = batch_samples if batch_idx < num_batches-1 or remainder==0 else remainder
                        predictions = eval_stg.predict(scene,
                                                       timesteps=timesteps,
                                                       ph=ph,
                                                       num_samples=current_samples,
                                                       min_future_timesteps=8,
                                                       z_mode=False,
                                                       gmm_mode=False,
                                                       full_dist=False,
                                                       img_encodings=img_feat)
                        if not predictions:
                            continue
                        # 合并 predictions
                        for t, node_dict in predictions.items():
                            if t not in all_predictions:
                                all_predictions[t] = {}
                            for node, traj in node_dict.items():
                                if node not in all_predictions[t]:
                                    all_predictions[t][node] = traj
                                else:
                                    # 沿样本维度拼接 (假设 traj 形状为 [num_samples, 1, ph, 2] 或其他)
                                    all_predictions[t][node] = np.concatenate([all_predictions[t][node], traj], axis=0)

                        # 及时清理显存
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                    if not all_predictions:
                        continue

                    # 使用合并后的 predictions 计算统计量
                    prediction_dict, _, _ = utils.prediction_output_to_trajectories(all_predictions,
                                                                                    scene.dt,
                                                                                    max_hl,
                                                                                    ph,
                                                                                    prune_ph_to_future=False)
                    eval_road_viols_batch = []
                    for t in prediction_dict.keys():
                        for node in prediction_dict[t].keys():
                            if node.type == args.node_type:
                                viols = compute_road_violations(prediction_dict[t][node],
                                                                scene.map[args.node_type],
                                                                channel=0)
                                if viols == args.num_samples_full:
                                    viols = 0
                                eval_road_viols_batch.append(viols)
                    batch_error_dict = evaluation.compute_batch_statistics(all_predictions,
                                                                           scene.dt,
                                                                           max_hl=max_hl,
                                                                           ph=ph,
                                                                           node_type_enum=env.NodeType,
                                                                           map=None,
                                                                           prune_ph_to_future=False)
                    eval_ade_full.extend(batch_error_dict[args.node_type]['ade'])
                    eval_fde_full.extend(batch_error_dict[args.node_type]['fde'])
                    eval_kde_full.extend(batch_error_dict[args.node_type]['kde'])
                    eval_road_viols_full.extend(eval_road_viols_batch)

                    # 清理合并后的 predictions
                    del all_predictions
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # 保存Full Mode结果
            print(f"Full Mode - ADE Mean: {np.mean(eval_ade_full):.4f}, FDE Mean: {np.mean(eval_fde_full):.4f}")
            pd.DataFrame({'value': eval_ade_full, 'metric': 'ade', 'type': 'full'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_ade_full.csv"), index=False)
            pd.DataFrame({'value': eval_fde_full, 'metric': 'fde', 'type': 'full'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_fde_full.csv"), index=False)
            pd.DataFrame({'value': eval_kde_full, 'metric': 'kde', 'type': 'full'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_kde_full.csv"), index=False)
            pd.DataFrame({'value': eval_road_viols_full, 'metric': 'road_viols', 'type': 'full'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_rv_full.csv"), index=False)
            print_gpu_memory("Full Mode评估完成")

    print("\n========== 所有评估完成 ==========")



if __name__ == "__main__":
    evaluate(args)