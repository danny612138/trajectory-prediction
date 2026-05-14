import sys
import os
import dill
import json
import argparse
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
sys.path.append("../../master")

from model.model_registrar import ModelRegistrar
from model.trajectron import Trajectron
import evaluation
import utils
from scipy.interpolate import RectBivariateSpline
from environment.scene import Scene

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
parser.add_argument("--batch_size", help="batch size for scene processing", type=int, default=64)
parser.add_argument("--num_samples_full", help="num samples for full evaluation", type=int, default=2000)
args = parser.parse_args()

# 辅助函数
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
def load_model(model_dir, env, ts=100):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    target_dtype = torch.float32  # 强制所有层为float32
    
    # 加载模型注册表
    model_registrar = ModelRegistrar(model_dir, device)
    model_registrar.load_models(ts)
    
    # 统一所有模型层为float32（核心）
    for model_name, model in model_registrar.model_dict.items():
        if isinstance(model, torch.nn.Module):
            # 强制转换为float32，覆盖原有dtype
            model.to(device=device, dtype=target_dtype)
            
            # 冻结参数 + 确保参数dtype是float32
            for param in model.parameters():
                param.requires_grad = False
                param.data = param.data.to(dtype=target_dtype)
                if param.grad is not None:
                    param.grad.data = param.grad.data.to(dtype=target_dtype)
            
            model.eval()
            
            # 额外：强制llm_proj（如果存在）为float32
            if hasattr(model, 'llm_proj') and model.llm_proj is not None:
                model.llm_proj = model.llm_proj.to(dtype=target_dtype)
            elif hasattr(model, 'llm_proj') and model.llm_proj is None:
                print(f"⚠️  警告：模型 {model_name} 的llm_proj层未初始化（值为None）")
                        
        
    
    # 加载超参数
    with open(os.path.join(model_dir, 'config.json'), 'r') as config_json:
        hyperparams = json.load(config_json)

    # 初始化Trajectron
    trajectron = Trajectron(model_registrar, hyperparams, None, device)
    trajectron.set_environment(env)
    trajectron.set_annealing_params()
    
    return trajectron, hyperparams

# 主程序逻辑
if __name__ == "__main__":
    # 初始化显存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print_gpu_memory("程序启动")

    # 加载环境数据
    with open(args.data, 'rb') as f:
        env = dill.load(f, encoding='latin1')

    # 加载模型
    eval_stg, hyperparams = load_model(args.model, env, ts=args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"模型加载完成，使用设备：{device}，统一dtype：float32")
    print_gpu_memory("模型加载完成")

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
            # GMM Z Mode (Most Likely)
            eval_ade_ml = np.array([])
            eval_fde_ml = np.array([])
            print("-- Evaluating GMM Z Mode (Most Likely)")
            
            for batch_scenes in tqdm(scene_loader):
                for scene in batch_scenes:
                    timesteps = np.arange(scene.timesteps)
                    predictions = eval_stg.predict(scene,
                                                   timesteps,
                                                   ph,
                                                   num_samples=1,
                                                   min_future_timesteps=8,
                                                   z_mode=True,
                                                   gmm_mode=True,
                                                   full_dist=False)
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
            
            # 保存GMM Z Mode结果（确保目录存在）
            os.makedirs(args.output_path, exist_ok=True)
            print(f"GMM Z Mode - FDE Mean: {np.mean(eval_fde_ml):.4f}")
            pd.DataFrame({'value': eval_ade_ml, 'metric': 'ade', 'type': 'ml'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_ade_most_likely_z.csv"), index=False)
            pd.DataFrame({'value': eval_fde_ml, 'metric': 'fde', 'type': 'ml'}
                         ).to_csv(os.path.join(args.output_path, f"{args.output_tag}_{ph}_fde_most_likely_z.csv"), index=False)
            print_gpu_memory("GMM Z Mode评估完成")

            # Full Mode
            eval_ade_full = np.array([])
            eval_fde_full = np.array([])
            eval_kde_full = np.array([])
            eval_road_viols_full = np.array([])
            print("-- Evaluating Full Mode")
            
            for batch_scenes in tqdm(scene_loader):
                for scene in batch_scenes:
                    timesteps = np.arange(scene.timesteps)
                    predictions = eval_stg.predict(scene,
                                                   timesteps,
                                                   ph,
                                                   num_samples=args.num_samples_full,
                                                   min_future_timesteps=8,
                                                   z_mode=False,
                                                   gmm_mode=False,
                                                   full_dist=False)
                    if not predictions:
                        continue
                    prediction_dict, _, _ = utils.prediction_output_to_trajectories(predictions,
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
                    batch_error_dict = evaluation.compute_batch_statistics(predictions,
                                                                           scene.dt,
                                                                           max_hl=max_hl,
                                                                           ph=ph,
                                                                           node_type_enum=env.NodeType,
                                                                           map=None,
                                                                           prune_ph_to_future=False)
                    eval_ade_full = np.hstack((eval_ade_full, batch_error_dict[args.node_type]['ade']))
                    eval_fde_full = np.hstack((eval_fde_full, batch_error_dict[args.node_type]['fde']))
                    eval_kde_full = np.hstack((eval_kde_full, batch_error_dict[args.node_type]['kde']))
                    eval_road_viols_full = np.hstack((eval_road_viols_full, eval_road_viols_batch))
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