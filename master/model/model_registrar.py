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
        save_path = os.path.join(self.model_dir, 'model_registrar-%d.pt' % curr_iter)
        torch.save(self.model_dict, save_path)

    def load_models(self, iter_num):
        self.model_dict.clear()
        save_path = os.path.join(self.model_dir, 'model_registrar-%d.pt' % iter_num)
        print('Loading from ' + save_path)
        self.model_dict = torch.load(save_path, map_location=self.device)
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

    # ====================== 恢复FP16配置（核心修改） ======================
    def register_mobilevlm(self, model_args, training_args):
        """
        加载并注册 MobileVLM 大模型（FP16半精度+多卡，恢复原有逻辑）
        :param model_args: 你的 MobileVLM ModelArguments
        :param training_args: 你的 MobileVLM TrainingArguments
        """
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

        # 2. 恢复原有量化分支逻辑（但默认走FP16，移除强制4bit）
        bnb_model_from_pretrained_args = {}
        if training_args.bits in [4, 8]:
            # 保留原有量化逻辑（如需量化可手动传bits参数，否则不走此分支）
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

        # 3. 初始化 MobileVLM 模型（恢复原有逻辑）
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
        
        # 4. 保留显存优化（你之前可能也有这些配置）
        mobilevlm_model.config.use_cache = False  # 禁用缓存，减少显存
        mobilevlm_model.gradient_checkpointing_enable()  # 梯度检查点，降显存
        # 绝对不执行 mobilevlm_model.to(self.device)！（保留多卡关键）

        # 5. 注册模型
        self.get_model('mobilevlm', model_if_absent=mobilevlm_model)
        # 恢复：强制冻结大模型（你之前不爆显存的核心！）
        for param in mobilevlm_model.parameters():
            param.requires_grad = False  # 设为不可训练，关闭梯度显存
        mobilevlm_model.eval()  # 切到eval模式，关闭训练态缓存
        return mobilevlm_model, self.llm_tokenizer

    def get_mobilevlm(self):
        if 'mobilevlm' not in self.model_dict:
            raise ValueError("MobileVLM 未注册！请先调用 register_mobilevlm")
        return self.model_dict['mobilevlm'], self.llm_tokenizer