import os
import torch
import transformers
import torch.nn as nn
from mobilevlm.model.mobilellama import MobileLlamaForCausalLM

def get_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")  

class ModelRegistrar(nn.Module):
    def __init__(self, model_dir, device):
        super(ModelRegistrar, self).__init__()
        self.model_dict = nn.ModuleDict()
        self.model_dir = model_dir
        self.device = device
        self.llm_tokenizer = None
        self.llm_model_args = None

    def forward(self):
        raise NotImplementedError('Although ModelRegistrar is a nn.Module, it is only to store parameters.')

    def get_model(self, name, model_if_absent=None):
        if name in self.model_dict:
            return self.model_dict[name]
        elif model_if_absent is not None:
            # 保留关键优化：mobilevlm跳过手动to(device)，避免覆盖多卡分配
            if name == 'mobilevlm':
                self.model_dict[name] = model_if_absent  # 不执行to(device)
            else:
                self.model_dict[name] = model_if_absent.to(self.device)
            return self.model_dict[name]
        else:
            raise ValueError(f'{name} was never initialized in this Registrar!')

    def get_name_match(self, name):
        ret_model_list = nn.ModuleList()
        for key in self.model_dict.keys():
            if name in key:
                ret_model_list.append(self.model_dict[key])
        return ret_model_list

    def get_all_but_name_match(self, name):
        ret_model_list = nn.ModuleList()
        for key in self.model_dict.keys():
            if name not in key:
                ret_model_list.append(self.model_dict[key])
        return ret_model_list

    def print_model_names(self):
        print(self.model_dict.keys())

    def save_models(self, curr_iter):
        """
        修改后：仅保存模型的state_dict（参数），而非整个模型实例，解决pickle局部函数报错
        """
        save_path = os.path.join(self.model_dir, 'model_registrar-%d.pt' % curr_iter)
        
        # 构建仅包含模型参数（state_dict）的字典，跳过None值
        state_dict_dict = {}
        for model_name, model in self.model_dict.items():
            if model is not None:
                # 只保存参数，不保存模型实例本身
                state_dict_dict[model_name] = model.state_dict()
        
        # 保存参数字典（核心修改：替代原torch.save(self.model_dict, save_path)）
        torch.save(state_dict_dict, save_path)
        print(f"✅ 模型参数已保存到: {save_path}")

    def load_models(self, iter_num):
        save_path = os.path.join(self.model_dir, 'model_registrar-%d.pt' % iter_num)
        print('Loading from ' + save_path)
        
        loaded_obj = torch.load(save_path, map_location=self.device)
        # 判断是旧格式（整个model_dict）还是新格式（state_dict_dict）
        if isinstance(loaded_obj, dict) and all(isinstance(v, torch.nn.Module) for v in loaded_obj.values()):
            # 旧格式：直接替换model_dict（兼容）
            self.model_dict = loaded_obj
        else:
            # 新格式：加载参数到现有模型
            for model_name, state_dict in loaded_obj.items():
                if model_name in self.model_dict and self.model_dict[model_name] is not None:
                    self.model_dict[model_name].load_state_dict(state_dict)
        
        print('Loaded!')

    def to(self, device):
        for name, model in self.model_dict.items():
            # 保留关键优化：mobilevlm跳过设备迁移，避免覆盖多卡分配
            if name == 'mobilevlm':
                continue  
            if get_model_device(model) != device:
                model.to(device)
        if self.llm_tokenizer is not None:
            pass  # tokenizer无需迁移

    def register_mobilevlm(self, model_args, training_args):
        self.llm_model_args = model_args
        # 1. 加载 tokenizer（完全保留原有逻辑）
        if 'mpt' in model_args.model_name_or_path:
            self.llm_tokenizer = transformers.AutoTokenizer.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                model_max_length=training_args.model_max_length,
                padding_side="right"
            )
        else:
            self.llm_tokenizer = transformers.AutoTokenizer.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                model_max_length=training_args.model_max_length,
                padding_side="right",
                use_fast=False,
            )
        # 设置 pad token（完全保留原有逻辑）
        if model_args.version == "v0" and self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = "[PAD]"
        else:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.unk_token

        bnb_model_from_pretrained_args = {}
        if training_args.bits in [4, 8]:
            from transformers import BitsAndBytesConfig
            compute_dtype = (torch.float16 if training_args.fp16 else 
                             torch.bfloat16 if training_args.bf16 else torch.float32)
            bnb_model_from_pretrained_args.update(dict(
                device_map="auto",  
                load_in_4bit=training_args.bits == 4,
                load_in_8bit=training_args.bits == 8,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=training_args.bits == 4,
                    load_in_8bit=training_args.bits == 8,
                    llm_int8_threshold=6.0,
                    llm_int8_has_fp_weight=False,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=training_args.double_quant,
                    bnb_4bit_quant_type=training_args.quant_type
                )
            ))
        else:
            bnb_model_from_pretrained_args.update(dict(
                device_map="auto",  # 保留多卡分配（关键优化）
                torch_dtype=torch.float32,  
                low_cpu_mem_usage=True,      
            ))

        if not model_args.no_loading_pretrained_llm:
            mobilevlm_model = MobileLlamaForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                **bnb_model_from_pretrained_args
            )
        else:
            mobilevlm_model = MobileLlamaForCausalLM.from_pretrained(
                model_args.model_name_or_path,
                cache_dir=training_args.cache_dir,
                **bnb_model_from_pretrained_args
            )
        
        mobilevlm_model.config.use_cache = False 
        mobilevlm_model.gradient_checkpointing_enable()  

        # 5. 注册模型
        self.get_model('mobilevlm', model_if_absent=mobilevlm_model)
        return mobilevlm_model, self.llm_tokenizer

    def get_mobilevlm(self):
        if 'mobilevlm' not in self.model_dict:
            raise ValueError("MobileVLM 未注册！请先调用 register_mobilevlm")
        return self.model_dict['mobilevlm'], self.llm_tokenizer