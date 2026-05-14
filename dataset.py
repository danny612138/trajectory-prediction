from torch.utils import data
import numpy as np
import torch
from .preprocessing import get_node_timestep_data

class EnvironmentDataset(object):
    def __init__(self, env, state, pred_state, node_freq_mult, scene_freq_mult, hyperparams, text_feats_dict=None, **kwargs):
        self.env = env
        self.state = state
        self.pred_state = pred_state
        self.hyperparams = hyperparams
        self.max_ht = self.hyperparams['maximum_history_length']
        self.max_ft = kwargs['min_future_timesteps']
        self.node_type_datasets = list()
        self._augment = False
        for node_type in env.NodeType:
            if node_type not in hyperparams['pred_state']:
                continue
            self.node_type_datasets.append(NodeTypeDataset(
                env, node_type, state, pred_state, node_freq_mult,
                scene_freq_mult, hyperparams,
                text_feats_dict=text_feats_dict,  # 显式传递
                **kwargs
            ))

    @property
    def augment(self):
        return self._augment

    @augment.setter
    def augment(self, value):
        self._augment = value
        for node_type_dataset in self.node_type_datasets:
            node_type_dataset.augment = value

    def __iter__(self):
        return iter(self.node_type_datasets)


class NodeTypeDataset(data.Dataset):
    def __init__(self, env, node_type, state, pred_state, node_freq_mult,
                 scene_freq_mult, hyperparams, augment=False, text_feats_dict=None, **kwargs):
        self.env = env
        self.state = state
        self.pred_state = pred_state
        self.hyperparams = hyperparams
        self.max_ht = self.hyperparams['maximum_history_length']
        self.max_ft = kwargs.get('min_future_timesteps', self.hyperparams['prediction_horizon'])
        self.augment = augment
        self.text_feats_dict = text_feats_dict
        self.node_type = node_type
        # 提取 present_nodes 需要的参数，其他参数丢弃（或保留但不使用）
        self.min_ht = kwargs.get('min_history_timesteps', self.max_ht)
        self.min_ft = kwargs.get('min_future_timesteps', self.max_ft)
        self.index = self.index_env(node_freq_mult, scene_freq_mult)
        self.len = len(self.index)
        self.edge_types = [edge_type for edge_type in env.get_edge_types() if edge_type[0] is node_type]

    def index_env(self, node_freq_mult, scene_freq_mult):
        index = list()
        for scene in self.env.scenes:
            present_node_dict = scene.present_nodes(
                np.arange(0, scene.timesteps),
                type=self.node_type,
                min_history_timesteps=self.min_ht,
                min_future_timesteps=self.min_ft
            )
            for t, nodes in present_node_dict.items():
                for node in nodes:
                    index += [(scene, t, node)] *\
                             (scene.frequency_multiplier if scene_freq_mult else 1) *\
                             (node.frequency_multiplier if node_freq_mult else 1)
        return index

    def __len__(self):
        return self.len

    def __getitem__(self, i):
        (scene, t, node) = self.index[i]

        if self.augment:
            scene = scene.augment()
            node = scene.get_node_by_id(node.id)

        data = get_node_timestep_data(self.env, scene, t, node, self.state, self.pred_state,
                                      self.edge_types, self.max_ht, self.max_ft, self.hyperparams)

        scene_id = int(scene.name) if scene.name.isdigit() else int(scene.name.split('-')[1])

        pos_feats = None
        neg_feat = None
        if self.text_feats_dict is not None:
            key = (scene_id, node.id)   # node.id 是 instance_token
            pos_feats, neg_feat = self.text_feats_dict.get(key, (None, None))

        if isinstance(data, tuple):
            return data + (scene_id, pos_feats, neg_feat)
        else:
            return (data, scene_id, pos_feats, neg_feat)