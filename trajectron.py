import torch
import numpy as np
from model.mgcvae import MultimodalGenerativeCVAE
from model.dataset import get_timesteps_data, restore
from torch import nn
class Trajectron(object):
    def __init__(self, model_registrar, hyperparams, log_writer, device):
        super(Trajectron, self).__init__()
        self.hyperparams = hyperparams
        self.log_writer = log_writer
        self.device = device
        self.curr_iter = 0

        self.model_registrar = model_registrar
        self.node_models_dict = dict()
        self.nodes = set()

        self.env = None

        self.min_ht = self.hyperparams['minimum_history_length']
        self.max_ht = self.hyperparams['maximum_history_length']
        self.ph = self.hyperparams['prediction_horizon']
        self.state = self.hyperparams['state']
        self.state_length = dict()
        for state_type in self.state.keys():
            self.state_length[state_type] = int(
                np.sum([len(entity_dims) for entity_dims in self.state[state_type].values()])
            )
        self.pred_state = self.hyperparams['pred_state']

        # ====================== 新增：MobileVLM 配置 ======================
        self.llm_input_dim = hyperparams.get('llm_input_dim', 256)    # 节点编码器输出维度
        self.llm_output_dim = hyperparams.get('llm_output_dim', 256)  # 需匹配原解码器输入维度
        # 投影层：将大模型输出映射到解码器输入维度（防止维度不匹配）
        self.llm_proj = nn.Linear(hyperparams.get('mobilevlm_hidden_dim', 4096), self.llm_output_dim).to(device)
        self._model_created = False  # 标志位，确保模型只创建一次

    def set_environment(self, env, node_type_filter=None):
        
        self._models_created = True
        self.env = env
        self.node_models_dict.clear()
        edge_types = env.get_edge_types()

        for node_type in env.NodeType:
            if node_type_filter is not None and node_type != node_type_filter:
                continue
            if node_type in self.pred_state.keys():
                # 传递 MobileVLM 相关参数给 MGCVAE
                self.hyperparams['llm_input_dim'] = 256 
                self.hyperparams['mobilevlm_hidden_dim'] = 4096  # MobileVLM 隐藏层维度（根据你的模型调整）
                self.hyperparams['llm_fusion_weight'] = 0.5  # 轨迹特征和大模型特征的融合权重
                self.hyperparams['freeze_mobilevlm'] = False  # 冻结大模型参数（训练时不更新，节省显存）
                self.node_models_dict[node_type] = MultimodalGenerativeCVAE(
                    env=env,
                    node_type=node_type,
                    model_registrar=self.model_registrar,
                    hyperparams=self.hyperparams,
                    device=self.device,
                    edge_types=edge_types,
                    log_writer=self.log_writer
                )

    def set_curr_iter(self, curr_iter):
        self.curr_iter = curr_iter
        for node_str, model in self.node_models_dict.items():
            model.set_curr_iter(curr_iter)

    def set_annealing_params(self):
        for node_str, model in self.node_models_dict.items():
            model.set_annealing_params()

    def step_annealers(self, node_type=None):
        if node_type is None:
            for node_type in self.node_models_dict:
                self.node_models_dict[node_type].step_annealers()
        else:
            self.node_models_dict[node_type].step_annealers()

    def train_loss(self, batch, node_type, img_encodings=None, pos_text_feats_list=None, neg_text_feats_list=None):
        (first_history_index, x_t, y_t, x_st_t, y_st_t, neighbors_data_st,
        neighbors_edge_value, robot_traj_st_t, map) = batch

        img_encodings = img_encodings.to(self.device)

        x = x_t.to(self.device)
        y = y_t.to(self.device)
        x_st_t = x_st_t.to(self.device)
        y_st_t = y_st_t.to(self.device)
        if robot_traj_st_t is not None:
            robot_traj_st_t = robot_traj_st_t.to(self.device)
        if type(map) == torch.Tensor:
            map = map.to(self.device)

        model = self.node_models_dict[node_type]
        loss = model.train_loss(inputs=x,
                                inputs_st=x_st_t,
                                first_history_indices=first_history_index,
                                labels=y,
                                labels_st=y_st_t,
                                neighbors=restore(neighbors_data_st),
                                neighbors_edge_value=restore(neighbors_edge_value),
                                robot=robot_traj_st_t,
                                map=map,
                                prediction_horizon=self.ph,
                                img_encodings=img_encodings,
                                pos_text_feats_list=pos_text_feats_list,   # 新增
                                neg_text_feats_list=neg_text_feats_list)   # 新增
        return loss
    
    def eval_loss(self, batch, node_type, img_encodings=None):  # 新增 img_encodings 参数
        (first_history_index, x_t, y_t, x_st_t, y_st_t, neighbors_data_st,
        neighbors_edge_value, robot_traj_st_t, map) = batch

        
        img_encodings = img_encodings.to(self.device)

        # 原有设备对齐逻辑
        x = x_t.to(self.device)
        y = y_t.to(self.device)
        x_st_t = x_st_t.to(self.device)
        y_st_t = y_st_t.to(self.device)
        if robot_traj_st_t is not None:
            robot_traj_st_t = robot_traj_st_t.to(self.device)
        if type(map) == torch.Tensor:
            map = map.to(self.device)

        model = self.node_models_dict[node_type]
        nll = model.eval_loss(inputs=x,
                            inputs_st=x_st_t,
                            first_history_indices=first_history_index,
                            labels=y,
                            labels_st=y_st_t,
                            neighbors=restore(neighbors_data_st),
                            neighbors_edge_value=restore(neighbors_edge_value),
                            robot=robot_traj_st_t,
                            map=map,
                            prediction_horizon=self.ph,
                            # ========== 新增：传递图像编码到 MGCVAE 的 eval_loss ==========
                            img_encodings=img_encodings)
        return nll.cpu().detach().numpy()

    @torch.no_grad()
    def predict(self, scene, timesteps, ph, num_samples=1, min_future_timesteps=0,
                min_history_timesteps=1, z_mode=False, gmm_mode=False, full_dist=True, all_z_sep=False,
                img_encodings=None):  # 新增 img_encodings 参数
        predictions_dict = {}
        for node_type in self.env.NodeType:
            if node_type not in self.pred_state:
                continue
            if node_type not in self.node_models_dict:  # 添加这一行，跳过未创建的模型
                continue
            model = self.node_models_dict[node_type]
            batch = get_timesteps_data(env=self.env, scene=scene, t=timesteps, node_type=node_type, state=self.state,
                                    pred_state=self.pred_state, edge_types=model.edge_types,
                                    min_ht=min_history_timesteps, max_ht=self.max_ht, min_ft=min_future_timesteps,
                                    max_ft=min_future_timesteps, hyperparams=self.hyperparams)
            if batch is None:
                continue
            (first_history_index, x_t, y_t, x_st_t, y_st_t, neighbors_data_st,
            neighbors_edge_value, robot_traj_st_t, map), nodes, timesteps_o = batch

            # ========== 新增：处理图像编码（推理阶段） ==========
            if img_encodings is not None:
                img_encodings = img_encodings.to(self.device)
            else:
                batch_size = x_t.shape[0]
                img_encodings = torch.zeros((batch_size, 512), device=self.device)

            x = x_t.to(self.device)
            x_st_t = x_st_t.to(self.device)
            if robot_traj_st_t is not None:
                robot_traj_st_t = robot_traj_st_t.to(self.device)
            if type(map) == torch.Tensor:
                map = map.to(self.device)

            predictions = model.predict(inputs=x,
                                        inputs_st=x_st_t,
                                        first_history_indices=first_history_index,
                                        neighbors=neighbors_data_st,
                                        neighbors_edge_value=neighbors_edge_value,
                                        robot=robot_traj_st_t,
                                        map=map,
                                        prediction_horizon=ph,
                                        num_samples=num_samples,
                                        z_mode=z_mode,
                                        gmm_mode=gmm_mode,
                                        full_dist=full_dist,
                                        all_z_sep=all_z_sep,
                                        # ========== 新增：传递图像编码到 MGCVAE 的 predict ==========
                                        img_encodings=img_encodings)

            predictions_np = predictions.cpu().detach().numpy()
            for i, ts in enumerate(timesteps_o):
                if ts not in predictions_dict.keys():
                    predictions_dict[ts] = dict()
                predictions_dict[ts][nodes[i]] = np.transpose(predictions_np[:, [i]], (1, 0, 2, 3))
        return predictions_dict