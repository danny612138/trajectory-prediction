import torch
from torch import nn, optim, utils
import numpy as np
import os
import time
import dill
import json
import random
import pathlib
import warnings
from tqdm import tqdm
import visualization
import evaluation
import matplotlib.pyplot as plt
from argument_parser import args
from model.trajectron import Trajectron
from model.model_registrar import ModelRegistrar
from model.model_utils import cyclical_lr
from model.dataset import EnvironmentDataset, collate
from tensorboardX import SummaryWriter
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, List
import transformers
import copy
from vision_encoder import build_vision_tower
from nuscenes import NuScenes

from PIL import Image
import torchvision.transforms as transforms
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes
from transformers import CLIPProcessor, CLIPModel

@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="facebook/opt-125m")
    version: Optional[str] = field(default="v0")
    freeze_backbone: bool = field(default=False)
    tune_mm_mlp_adapter: bool = field(default=False)
    mm_vision_select_layer: Optional[int] = field(default=-1)   # default to the last layer
    pretrain_mm_mlp_adapter: Optional[str] = field(default=None)
    mm_projector_type: Optional[str] = field(default='linear')
    mm_use_im_start_end: bool = field(default=False)
    mm_use_im_patch_token: bool = field(default=True)
    mm_vision_tower: Optional[str] = field(default="/public/home/liuwx/ad/master/clip-vit-large-patch14-336")  # 你的本地CLIP路径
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
    model_max_length: int = field(
        default=512,
    )
    double_quant: bool = field(
        default=True,
    )
    quant_type: str = field(
        default="nf4",
    )
    bits: int = field(
        default=32,
    )
    lora_enable: bool = False
    lora_r: int = 64
    mobilevlm_bits : int = 16
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_weight_path: str = ""
    lora_bias: str = "none"
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = field(default=False)
    
    
if not torch.cuda.is_available() or args.device == 'cpu':
    args.device = torch.device('cpu')
else:
    if torch.cuda.device_count() == 1:
        # If you have CUDA_VISIBLE_DEVICES set, which you should,
        # then this will prevent leftover flag arguments from
        # messing with the device allocation.
        args.device = 'cuda:0'

    args.device = torch.device(args.device)

if args.eval_device is None:
    args.eval_device = torch.device('cpu')

# This is needed for memory pinning using a DataLoader (otherwise memory is pinned to cuda:0 by default)
torch.cuda.set_device(args.device)

if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)


def main():
    # Load hyperparameters from json
    if not os.path.exists(args.conf):
        print('Config json not found!')
    with open(args.conf, 'r', encoding='utf-8') as conf_json:
        hyperparams = json.load(conf_json)
    hyperparams['mobilevlm_model_path'] = "/public/home/liuwx/ad/master/MobileVLM_V2-1.7B"  # 如 "facebook/opt-125m" 或本地路径
    hyperparams['mobilevlm_version'] = "v0"
    hyperparams['mobilevlm_bits'] = 32
    hyperparams['mobilevlm_lora_enable'] = False
    llm_model_args = ModelArguments(
        model_name_or_path=hyperparams['mobilevlm_model_path'],
        version=hyperparams['mobilevlm_version'],
        freeze_backbone=False,  
        tune_mm_mlp_adapter=False,
        mm_vision_tower="/public/home/liuwx/ad/master/clip-vit-large-patch14-336",  # 你的本地CLIP路径
        mm_vision_select_layer=-1,  # 选择最后一层特征
        mm_vision_select_feature="patch",  # 选择patch特征
        vision_tower_type="clip",  # 指定为clip类型
        no_loading_pretrained_llm=False
    )
    
    clip_model = CLIPModel.from_pretrained(llm_model_args.mm_vision_tower).to(args.device)
    clip_processor = CLIPProcessor.from_pretrained(llm_model_args.mm_vision_tower)
    first_images_json_path = "/public/home/liuwx/json_file/train_mini.json"  # 请根据实际路径修改
    with open(first_images_json_path, 'r') as f:
        scene_first_images = json.load(f)  # 键为 scene_id 的字符串，值为摄像头->文件名字典
    print(f"已加载场景第一帧图像映射，共 {len(scene_first_images)} 个场景。")
    nusc_root = "/public/home/liuwx/ad/experiments/nuScenes/v1.0-mini"

    nusc = NuScenes(version='v1.0-mini', dataroot=nusc_root, verbose=False)
    scene_token_to_id = {}
    for scene in nusc.scene:
        scene_id = int(scene['name'].split('-')[1])
        scene_token_to_id[scene['token']] = scene_id

    vision_tower = build_vision_tower(llm_model_args,delay_load=False)
    vision_tower = vision_tower.to(args.device)
    print(f"✅ 成功加载 CLIPVisionTower：")
    print(f"   - 模型路径：{llm_model_args.mm_vision_tower}")
    print(f"   - 特征层：{llm_model_args.mm_vision_select_layer}")
    print(f"   - 特征类型：{llm_model_args.mm_vision_select_feature}")
    print(f"   - 隐藏层维度：{vision_tower.hidden_size}")
    print(f"   - 设备：{vision_tower.device}")
    hyperparams['clip_hidden_size'] = vision_tower.hidden_size  # 关键：传递CLIP维度
    hyperparams['clip_feature_type'] = llm_model_args.mm_vision_select_feature  # 可选：传递特征类型
    nusc = NuScenes(
        version='v1.0-mini', 
        dataroot='/public/home/liuwx/ad/experiments/nuScenes/v1.0-mini',  # nuScenes根目录
        verbose=False
    )
    
    # 定义6个摄像头视角
    CAMERA_NAMES = [
        'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT', 'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'
    ]

    text_mapping = {}
    with open("/public/home/liuwx/matched_descriptions.json", 'r') as f:
        scene_text_data = json.load(f)
    for scene_id_str, cameras in scene_text_data.items():
        scene_id = int(scene_id_str)
        for camera, objects in cameras.items():
            for obj in objects:
                if 'instance_token' in obj and 'chatgpt_caption' in obj:
                    caption = obj['chatgpt_caption'][0] if isinstance(obj['chatgpt_caption'], list) else obj['chatgpt_caption']
                    text_mapping[(scene_id, obj['instance_token'])] = caption
    print(f"已加载 {len(text_mapping)} 个文本描述。")

    scene_fused_feat_cache = {}
    print("开始预计算场景视觉特征...")
    for scene_id_str, cam_images in scene_first_images.items():
        scene_id = int(scene_id_str)
        image_features = []
        for cam_name in CAMERA_NAMES:
            filename = cam_images.get(cam_name)
            if filename is None:
                image_features.append(torch.zeros(vision_tower.hidden_size, device=args.device))
                continue
            img_path = os.path.join(nusc.dataroot, 'samples', cam_name, filename)
            try:
                image = Image.open(img_path).convert('RGB')
                image_input = vision_tower.image_processor(images=image, return_tensors="pt")['pixel_values'].to(args.device)
                with torch.no_grad():
                    img_feat = vision_tower(image_input)  # (1, num_patches, hidden_size)
                img_feat = torch.mean(img_feat, dim=1).squeeze(0)  # (hidden_size,)
                image_features.append(img_feat)
            except Exception as e:
                print(f"⚠️ 加载图像失败 {img_path}: {e}")
                image_features.append(torch.zeros(vision_tower.hidden_size, device=args.device))
        fused_feat = torch.stack(image_features, dim=0).mean(dim=0)  # (hidden_size,)
        scene_fused_feat_cache[scene_id] = fused_feat
    print(f"✅ 场景特征预计算完成，共 {len(scene_fused_feat_cache)} 个场景。")

    def get_image_encoding(sample_token: str) -> torch.Tensor:
        sample = nusc.get('sample', sample_token)
        scene_token = sample['scene_token']
        scene_id = scene_token_to_id[scene_token]
        
        # 从预计算缓存中直接返回特征
        if scene_id in scene_fused_feat_cache:
            return scene_fused_feat_cache[scene_id]
        else:
            # 理论上不会发生，因为预计算已覆盖所有场景，但为防止意外，返回零向量
            print(f"⚠️ 场景 {scene_id} 未在缓存中找到，返回零向量！")
            return torch.zeros(vision_tower.hidden_size, device=args.device)
    
    # Add hyperparams from arguments
    hyperparams['dynamic_edges'] = args.dynamic_edges
    hyperparams['edge_state_combine_method'] = args.edge_state_combine_method
    hyperparams['edge_influence_combine_method'] = args.edge_influence_combine_method
    hyperparams['edge_addition_filter'] = args.edge_addition_filter
    hyperparams['edge_removal_filter'] = args.edge_removal_filter
    hyperparams['batch_size'] = args.batch_size
    hyperparams['k_eval'] = args.k_eval
    hyperparams['offline_scene_graph'] = args.offline_scene_graph
    hyperparams['incl_robot_node'] = args.incl_robot_node
    hyperparams['node_freq_mult_train'] = args.node_freq_mult_train
    hyperparams['node_freq_mult_eval'] = args.node_freq_mult_eval
    hyperparams['scene_freq_mult_train'] = args.scene_freq_mult_train
    hyperparams['scene_freq_mult_eval'] = args.scene_freq_mult_eval
    hyperparams['scene_freq_mult_viz'] = args.scene_freq_mult_viz
    hyperparams['edge_encoding'] = not args.no_edge_encoding
    hyperparams['use_map_encoding'] = args.map_encoding
    hyperparams['augment'] = args.augment
    hyperparams['override_attention_radius'] = args.override_attention_radius
    
    hyperparams['llm_input_dim'] = 256    # 节点编码器输出维度
    hyperparams['llm_output_dim'] = 256   # 解码器输入维度
    

    print('-----------------------')
    print('| TRAINING PARAMETERS |')
    print('-----------------------')
    print(f'| MobileVLM Model: {hyperparams["mobilevlm_model_path"]}')
    print(f'| LLM Input Dim: {hyperparams["llm_input_dim"]}')
    print(f'| LLM Output Dim: {hyperparams["llm_output_dim"]}')
    print('| batch_size: %d' % args.batch_size)
    print('| device: %s' % args.device)
    print('| eval_device: %s' % args.eval_device)
    print('| Offline Scene Graph Calculation: %s' % args.offline_scene_graph)
    print('| EE state_combine_method: %s' % args.edge_state_combine_method)
    print('| EIE scheme: %s' % args.edge_influence_combine_method)
    print('| dynamic_edges: %s' % args.dynamic_edges)
    print('| robot node: %s' % args.incl_robot_node)
    print('| edge_addition_filter: %s' % args.edge_addition_filter)
    print('| edge_removal_filter: %s' % args.edge_removal_filter)
    print('| MHL: %s' % hyperparams['minimum_history_length'])
    print('| PH: %s' % hyperparams['prediction_horizon'])
    print('-----------------------')

    log_writer = None
    model_dir = None
    if not args.debug:
        # Create the log and model directiory if they're not present.
        model_dir = os.path.join(args.log_dir,
                                 'models_' + time.strftime('%d_%b_%Y_%H_%M_%S', time.localtime()) + args.log_tag)
        pathlib.Path(model_dir).mkdir(parents=True, exist_ok=True)

        # Save config to model directory
        with open(os.path.join(model_dir, 'config.json'), 'w') as conf_json:
            json.dump(hyperparams, conf_json)

        log_writer = SummaryWriter(log_dir=model_dir)

    # Load training and evaluation environments and scenes
    train_scenes = []
    train_data_path = os.path.join(args.data_dir, args.train_data_dict)
    with open(train_data_path, 'rb') as f:
        train_env = dill.load(f, encoding='latin1')

    for attention_radius_override in args.override_attention_radius:
        node_type1, node_type2, attention_radius = attention_radius_override.split(' ')
        train_env.attention_radius[(node_type1, node_type2)] = float(attention_radius)

    if train_env.robot_type is None and hyperparams['incl_robot_node']:
        train_env.robot_type = train_env.NodeType[0]  # TODO: Make more general, allow the user to specify?
        for scene in train_env.scenes:
            scene.add_robot_from_nodes(train_env.robot_type)

    train_scenes = train_env.scenes
    train_scenes_sample_probs = train_env.scenes_freq_mult_prop if args.scene_freq_mult_train else None
    text_feats_dict = torch.load("/public/home/liuwx/text_features.pt")
    train_dataset = EnvironmentDataset(train_env,
                                       hyperparams['state'],
                                       hyperparams['pred_state'],
                                       scene_freq_mult=hyperparams['scene_freq_mult_train'],
                                       node_freq_mult=hyperparams['node_freq_mult_train'],
                                       hyperparams=hyperparams,
                                       text_mapping=text_mapping,
                                       min_history_timesteps=hyperparams['minimum_history_length'],
                                       min_future_timesteps=hyperparams['prediction_horizon'],
                                       return_robot=not args.incl_robot_node,
                                       text_feats_dict=text_feats_dict)
    train_data_loader = dict()
    for node_type_data_set in train_dataset:
        if len(node_type_data_set) == 0:
            continue

        node_type_dataloader = utils.data.DataLoader(node_type_data_set,
                                                     collate_fn=collate,
                                                     pin_memory=False if args.device == 'cpu' else True,
                                                     batch_size=args.batch_size,
                                                     shuffle=True,
                                                     num_workers=args.preprocess_workers)
        train_data_loader[node_type_data_set.node_type] = node_type_dataloader

    print(f"Loaded training data from {train_data_path}")

    eval_scenes = []
    eval_scenes_sample_probs = None
    if args.eval_every is not None:
        eval_data_path = os.path.join(args.data_dir, args.eval_data_dict)
        with open(eval_data_path, 'rb') as f:
            eval_env = dill.load(f, encoding='latin1')

        for attention_radius_override in args.override_attention_radius:
            node_type1, node_type2, attention_radius = attention_radius_override.split(' ')
            eval_env.attention_radius[(node_type1, node_type2)] = float(attention_radius)

        if eval_env.robot_type is None and hyperparams['incl_robot_node']:
            eval_env.robot_type = eval_env.NodeType[0]  # TODO: Make more general, allow the user to specify?
            for scene in eval_env.scenes:
                scene.add_robot_from_nodes(eval_env.robot_type)

        eval_scenes = eval_env.scenes
        eval_scenes_sample_probs = eval_env.scenes_freq_mult_prop if args.scene_freq_mult_eval else None

        eval_dataset = EnvironmentDataset(eval_env,
                                          hyperparams['state'],
                                          hyperparams['pred_state'],
                                          scene_freq_mult=hyperparams['scene_freq_mult_eval'],
                                          node_freq_mult=hyperparams['node_freq_mult_eval'],
                                          hyperparams=hyperparams,
                                          min_history_timesteps=hyperparams['minimum_history_length'],
                                          min_future_timesteps=hyperparams['prediction_horizon'],
                                          return_robot=not args.incl_robot_node)
        eval_data_loader = dict()
        for node_type_data_set in eval_dataset:
            if len(node_type_data_set) == 0:
                continue

            node_type_dataloader = utils.data.DataLoader(node_type_data_set,
                                                         collate_fn=collate,
                                                         pin_memory=False if args.eval_device == 'cpu' else True,
                                                         batch_size=args.eval_batch_size,
                                                         shuffle=True,
                                                         num_workers=args.preprocess_workers)
            eval_data_loader[node_type_data_set.node_type] = node_type_dataloader

        print(f"Loaded evaluation data from {eval_data_path}")

    # Offline Calculate Scene Graph
    if hyperparams['offline_scene_graph'] == 'yes':
        print(f"Offline calculating scene graphs")
        for i, scene in enumerate(train_scenes):
            scene.calculate_scene_graph(train_env.attention_radius,
                                        hyperparams['edge_addition_filter'],
                                        hyperparams['edge_removal_filter'])
            print(f"Created Scene Graph for Training Scene {i}")

        for i, scene in enumerate(eval_scenes):
            scene.calculate_scene_graph(eval_env.attention_radius,
                                        hyperparams['edge_addition_filter'],
                                        hyperparams['edge_removal_filter'])
            print(f"Created Scene Graph for Evaluation Scene {i}")
    
    # 2. 构建 MobileVLM TrainingArguments
    llm_training_args = TrainingArguments(
        output_dir=os.path.join(model_dir, 'mobilevlm_checkpoints') if model_dir else './tmp',
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=1,
        learning_rate=1e-4,
        num_train_epochs=args.train_epochs,
        bits=hyperparams['mobilevlm_bits'],
        lora_enable=hyperparams['mobilevlm_lora_enable'],
        model_max_length=512
    )

    # ====================== 初始化 ModelRegistrar 并注册 MobileVLM ======================
    model_registrar = ModelRegistrar(model_dir, args.device)
    # 注册 MobileVLM 大模型
    model_registrar.register_mobilevlm(llm_model_args, llm_training_args)
    trajectron = Trajectron(model_registrar, hyperparams, log_writer, args.device)
    trajectron.set_environment(train_env)
    trajectron.set_annealing_params()
    print('Created Training Model.')

    eval_trajectron = None
    if args.eval_every is not None or args.vis_every is not None:
        eval_trajectron = Trajectron(model_registrar,
                                     hyperparams,
                                     log_writer,
                                     args.eval_device)
        eval_trajectron.set_environment(eval_env)
        eval_trajectron.set_annealing_params()
    print('Created Evaluation Model.')

    optimizer = dict()
    lr_scheduler = dict()
    for node_type in train_env.NodeType:
        if node_type not in hyperparams['pred_state']:
            continue
        # 获取 MobileVLM 投影层参数
        llm_proj_params = trajectron.llm_proj.parameters() if hasattr(trajectron, 'llm_proj') else []
        # 优化器分组
        optimizer[node_type] = optim.Adam([
            {'params': model_registrar.get_all_but_name_match('map_encoder').parameters()},
            {'params': model_registrar.get_name_match('map_encoder').parameters(), 'lr':0.0008},
            {'params': llm_proj_params, 'lr':1e-4},  # 大模型投影层学习率
        ], lr=hyperparams['learning_rate'])
        # 学习率调度器（保留）
        if hyperparams['learning_rate_style'] == 'const':
            lr_scheduler[node_type] = optim.lr_scheduler.ExponentialLR(optimizer[node_type], gamma=1.0)
        elif hyperparams['learning_rate_style'] == 'exp':
            lr_scheduler[node_type] = optim.lr_scheduler.ExponentialLR(optimizer[node_type],
                                                                       gamma=hyperparams['learning_decay_rate'])

    #################################
    #           TRAINING            #
    #################################
    curr_iter_node_type = {node_type: 0 for node_type in train_data_loader.keys()}
    for epoch in range(1, args.train_epochs + 1):
        model_registrar.to(args.device)
        train_dataset.augment = args.augment
        for node_type, data_loader in train_data_loader.items():
            curr_iter = curr_iter_node_type[node_type]
            pbar = tqdm(data_loader, ncols=80)
            for batch in pbar:
                # ---------- 从 batch 中提取场景 ID 和文本特征 ----------
                if isinstance(batch, (list, tuple)) and len(batch) == 12:
                    scene_ids = batch[-3]               # 场景ID列表
                    pos_feats_list = batch[-2]          # 每个元素为 (num_pos, feat_dim) 或 None
                    neg_feats_list = batch[-1]          # 每个元素为 (feat_dim,) 或 None
                    model_batch = batch[:-3]            # 前9个数据
                else:
                    scene_ids = []
                    pos_feats_list = []
                    neg_feats_list = []
                    model_batch = batch

                # ----- 获取 batch_size -----
                if isinstance(model_batch, (list, tuple)) and len(model_batch) >= 2:
                    x_t = model_batch[1]
                    if isinstance(x_t, torch.Tensor):
                        batch_size = x_t.shape[0]
                    else:
                        first_history_index = model_batch[0]
                        batch_size = len(first_history_index) if isinstance(first_history_index, (list, torch.Tensor)) else 0
                else:
                    batch_size = 0
                if batch_size == 0:
                    print("⚠️ 无法获取batch_size，使用零向量")
                    batch_size = 64  # 备选值，可能出错

                # ----- 构建图像特征张量 -----
                if scene_ids and batch_size > 0:
                    if len(scene_ids) != batch_size:
                        print(f"⚠️ scene_ids长度({len(scene_ids)})与batch_size({batch_size})不匹配，使用零向量")
                        img_encodings = torch.zeros(batch_size, vision_tower.hidden_size, device=args.device)
                    else:
                        img_features = [scene_fused_feat_cache.get(sid, torch.zeros(vision_tower.hidden_size, device=args.device)) for sid in scene_ids]
                        img_encodings = torch.stack(img_features, dim=0)
                else:
                    img_encodings = torch.zeros(batch_size, vision_tower.hidden_size, device=args.device)

                # ----- 训练步骤 -----
                trajectron.set_curr_iter(curr_iter)
                trajectron.step_annealers(node_type)
                optimizer[node_type].zero_grad()
                # 传入图像特征和正负文本特征列表
                train_loss = trajectron.train_loss(model_batch, node_type,
                                                img_encodings=img_encodings,
                                                pos_text_feats_list=pos_feats_list,
                                                neg_text_feats_list=neg_feats_list)
                pbar.set_description(f"Epoch {epoch}, {node_type} L: {train_loss.item():.2f}")
                train_loss.backward()
                if hyperparams['grad_clip'] is not None:
                    nn.utils.clip_grad_value_(model_registrar.parameters(), hyperparams['grad_clip'])
                optimizer[node_type].step()
                lr_scheduler[node_type].step()

                if not args.debug:
                    log_writer.add_scalar(f"{node_type}/train/learning_rate",
                                        lr_scheduler[node_type].get_lr()[0],
                                        curr_iter)
                    log_writer.add_scalar(f"{node_type}/train/loss", train_loss, curr_iter)

                curr_iter += 1
            curr_iter_node_type[node_type] = curr_iter
        train_dataset.augment = False
        #        VISUALIZATION          #
        #################################
        if args.vis_every is not None and not args.debug and epoch % args.vis_every == 0 and epoch > 0:
            max_hl = hyperparams['maximum_history_length']
            ph = hyperparams['prediction_horizon']
            with torch.no_grad():
                # Predict random timestep to plot for train data set
                if args.scene_freq_mult_viz:
                    scene = np.random.choice(train_scenes, p=train_scenes_sample_probs)
                else:
                    scene = np.random.choice(train_scenes)
                timestep = scene.sample_timesteps(1, min_future_timesteps=ph)
                predictions = trajectron.predict(scene,
                                                 timestep,
                                                 ph,
                                                 min_future_timesteps=ph,
                                                 z_mode=True,
                                                 gmm_mode=True,
                                                 all_z_sep=False,
                                                 full_dist=False)

                # Plot predicted timestep for random scene
                fig, ax = plt.subplots(figsize=(10, 10))
                visualization.visualize_prediction(ax,
                                                   predictions,
                                                   scene.dt,
                                                   max_hl=max_hl,
                                                   ph=ph,
                                                   map=scene.map['VISUALIZATION'] if scene.map is not None else None)
                ax.set_title(f"{scene.name}-t: {timestep}")
                log_writer.add_figure('train/prediction', fig, epoch)

                model_registrar.to(args.eval_device)
                # Predict random timestep to plot for eval data set
                if args.scene_freq_mult_viz:
                    scene = np.random.choice(eval_scenes, p=eval_scenes_sample_probs)
                else:
                    scene = np.random.choice(eval_scenes)
                timestep = scene.sample_timesteps(1, min_future_timesteps=ph)
                predictions = eval_trajectron.predict(scene,
                                                      timestep,
                                                      ph,
                                                      num_samples=20,
                                                      min_future_timesteps=ph,
                                                      z_mode=False,
                                                      full_dist=False)

                # Plot predicted timestep for random scene
                fig, ax = plt.subplots(figsize=(10, 10))
                visualization.visualize_prediction(ax,
                                                   predictions,
                                                   scene.dt,
                                                   max_hl=max_hl,
                                                   ph=ph,
                                                   map=scene.map['VISUALIZATION'] if scene.map is not None else None)
                ax.set_title(f"{scene.name}-t: {timestep}")
                log_writer.add_figure('eval/prediction', fig, epoch)

                # Predict random timestep to plot for eval data set
                predictions = eval_trajectron.predict(scene,
                                                      timestep,
                                                      ph,
                                                      min_future_timesteps=ph,
                                                      z_mode=True,
                                                      gmm_mode=True,
                                                      all_z_sep=True,
                                                      full_dist=False)

                # Plot predicted timestep for random scene
                fig, ax = plt.subplots(figsize=(10, 10))
                visualization.visualize_prediction(ax,
                                                   predictions,
                                                   scene.dt,
                                                   max_hl=max_hl,
                                                   ph=ph,
                                                   map=scene.map['VISUALIZATION'] if scene.map is not None else None)
                ax.set_title(f"{scene.name}-t: {timestep}")
                log_writer.add_figure('eval/prediction_all_z', fig, epoch)

        #################################
        #           EVALUATION          #
        #################################
        if args.eval_every is not None and not args.debug and epoch % args.eval_every == 0 and epoch > 0:
            max_hl = hyperparams['maximum_history_length']
            ph = hyperparams['prediction_horizon']
            model_registrar.to(args.eval_device)
            with torch.no_grad():
                # Calculate evaluation loss
                for node_type, data_loader in eval_data_loader.items():
                    eval_loss = []
                    print(f"Starting Evaluation @ epoch {epoch} for node type: {node_type}")
                    pbar = tqdm(data_loader, ncols=80)
                    for batch in pbar:
                        # ========== 关键修改2：评估阶段同样修复batch类型问题 ==========
                        # 判断batch类型，正确提取sample_tokens
                        if isinstance(batch, dict):
                            sample_tokens = batch.get('sample_tokens', [])
                        elif isinstance(batch, (list, tuple)):
                            sample_tokens = batch[0].get('sample_tokens', []) if len(batch) > 0 and isinstance(batch[0], dict) else []
                        else:
                            sample_tokens = []
                            print(f"警告：eval batch类型未知 ({type(batch)})，无法提取sample_tokens")
                        
                        img_encodings = []
                        for token in sample_tokens:
                            img_feat = get_image_encoding(token)
                            img_encodings.append(img_feat)
                        # 处理空的情况，避免torch.stack报错
                        if img_encodings:
                            img_encodings = torch.stack(img_encodings, dim=0).to(args.eval_device)
                        else:
                            img_encodings = torch.empty(0, vision_tower.hidden_size, device=args.eval_device)
                            
                        eval_loss_node_type = eval_trajectron.eval_loss(batch, node_type, img_encodings=img_encodings)
                        pbar.set_description(f"Epoch {epoch}, {node_type} L: {eval_loss_node_type.item():.2f}")
                        eval_loss.append({node_type: {'nll': [eval_loss_node_type]}})
                        del batch
                    evaluation.log_batch_errors(eval_loss,
                                                log_writer,
                                                f"{node_type}/eval_loss",
                                                epoch)

                # Predict batch timesteps for evaluation dataset evaluation
                eval_batch_errors = []
                for scene in tqdm(eval_scenes, desc='Sample Evaluation', ncols=80):
                    timesteps = scene.sample_timesteps(args.eval_batch_size)

                    predictions = eval_trajectron.predict(scene,
                                                          timesteps,
                                                          ph,
                                                          num_samples=50,
                                                          min_future_timesteps=ph,
                                                          full_dist=False)

                    eval_batch_errors.append(evaluation.compute_batch_statistics(predictions,
                                                                                 scene.dt,
                                                                                 max_hl=max_hl,
                                                                                 ph=ph,
                                                                                 node_type_enum=eval_env.NodeType,
                                                                                 map=scene.map))

                evaluation.log_batch_errors(eval_batch_errors,
                                            log_writer,
                                            'eval',
                                            epoch,
                                            bar_plot=['kde'],
                                            box_plot=['ade', 'fde'])

                # Predict maximum likelihood batch timesteps for evaluation dataset evaluation
                eval_batch_errors_ml = []
                for scene in tqdm(eval_scenes, desc='MM Evaluation', ncols=80):
                    timesteps = scene.sample_timesteps(scene.timesteps)

                    predictions = eval_trajectron.predict(scene,
                                                          timesteps,
                                                          ph,
                                                          num_samples=1,
                                                          min_future_timesteps=ph,
                                                          z_mode=True,
                                                          gmm_mode=True,
                                                          full_dist=False)

                    eval_batch_errors_ml.append(evaluation.compute_batch_statistics(predictions,
                                                                                    scene.dt,
                                                                                    max_hl=max_hl,
                                                                                    ph=ph,
                                                                                    map=scene.map,
                                                                                    node_type_enum=eval_env.NodeType,
                                                                                    kde=False))

                evaluation.log_batch_errors(eval_batch_errors_ml,
                                            log_writer,
                                            'eval/ml',
                                            epoch)

        if args.save_every is not None and args.debug is False and epoch % args.save_every == 0:
            model_registrar.save_models(epoch)


if __name__ == '__main__':
    main()