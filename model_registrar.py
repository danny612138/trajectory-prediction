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
            if name == 'mobilevlm':
                self.model_dict[name] = model_if_absent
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
        保存模型的状态字典，而不是整个模型对象。
        """
        save_path = os.path.join(self.model_dir, f'model_registrar-{curr_iter}.pt')
        state_dicts = {}
        for name, module in self.model_dict.items():
            if isinstance(module, nn.Module):
                # 对于 nn.Module 子类，保存 state_dict
                state_dicts[name] = module.state_dict()
            else:
                # 对于非 Module 对象（如 tokenizer），尝试直接保存（但可能失败）
                # 这里简单跳过，因为 tokenizer 通常不需要保存
                print(f"Warning: {name} is not a nn.Module, skipping state_dict saving.")
        torch.save(state_dicts, save_path)
        print(f"✅ Model state dicts saved to {save_path}")

    def load_models(self, iter_num):
        """
        加载模型的状态字典。
        注意：需要确保模型已经创建（即已经调用过 register_mobilevlm 等方法），
        此方法会从状态字典中恢复参数。
        """
        save_path = os.path.join(self.model_dir, f'model_registrar-{iter_num}.pt')
        print('Loading from ' + save_path)
        state_dicts = torch.load(save_path, map_location='cpu')
        for name, state_dict in state_dicts.items():
            if name in self.model_dict:
                module = self.model_dict[name]
                if isinstance(module, nn.Module):
                    module.load_state_dict(state_dict)
                    module.to(self.device)
                else:
                    print(f"Warning: {name} is not a nn.Module, cannot load state_dict.")
            else:
                print(f"Warning: {name} not found in current model_dict, skipping.")
        print('Loaded!')

    def to(self, device):
        for name, model in self.model_dict.items():
            if name == 'mobilevlm':
                continue
            if get_model_device(model) != device:
                model.to(device)
        if self.llm_tokenizer is not None:
            pass  # tokenizer 不需要迁移

    def register_mobilevlm(self, model_args, training_args):
        self.llm_model_args = model_args
        # 1. 加载 tokenizer（与原逻辑一致）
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
        # 设置 pad token
        if model_args.version == "v0" and self.llm_tokenizer.pad_token is None:
            self.llm_tokenizer.pad_token = "[PAD]"
        else:
            self.llm_tokenizer.pad_token = self.llm_tokenizer.unk_token

        # 2. 配置模型加载参数（显式指定设备，避免 device_map="auto" 导致模型分散）
        bnb_model_from_pretrained_args = {}
        if training_args.bits in [4, 8]:
            from transformers import BitsAndBytesConfig
            compute_dtype = (torch.float16 if training_args.fp16 else 
                             torch.bfloat16 if training_args.bf16 else torch.float32)
            bnb_model_from_pretrained_args.update(dict(
                device_map={"": self.device},          # 强制将整个模型放到 self.device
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
                device_map={"": self.device},          # 强制单设备
                torch_dtype=torch.float32,
                low_cpu_mem_usage=True,
            ))

        # 3. 加载模型
        mobilevlm_model = MobileLlamaForCausalLM.from_pretrained(
            model_args.model_name_or_path,
            cache_dir=training_args.cache_dir,
            **bnb_model_from_pretrained_args
        )

        # 4. 显存优化设置
        mobilevlm_model.config.use_cache = False
        mobilevlm_model.gradient_checkpointing_enable()

        # 5. 注册模型
        self.get_model('mobilevlm', model_if_absent=mobilevlm_model)
        return mobilevlm_model, self.llm_tokenizer

    def get_mobilevlm(self):
        if 'mobilevlm' not in self.model_dict:
            raise ValueError("MobileVLM 未注册！请先调用 register_mobilevlm")
        return self.model_dict['mobilevlm'], self.llm_tokenizer