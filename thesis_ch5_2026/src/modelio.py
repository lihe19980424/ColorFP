"""Pinned local text-mode loaders and shared fingerprint construction."""
import json
from collections.abc import Mapping
from pathlib import Path
import re

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from utils.transformers_config import TransformersConfig
from watermark.colorfp import ColorFP, ColorFPConfig
from watermark.colorfp_prefix import ColorFPPrefix, ColorFPPrefixConfig, ColorFPFlexible, ColorFPFlexibleConfig
from .common import HERE, protocol, sha


class PartitionTokenizer:
    """Delegate tokenization while supplying stable, portable partition metadata."""
    def __init__(self,tokenizer,spec):
        self.base=tokenizer
        folder=Path(spec['path'])
        names=['tokenizer.json','tokenizer.model','tokenizer_config.json','special_tokens_map.json','added_tokens.json','tekken.json']
        self.init_kwargs={'repo':spec['repo'],'revision':spec.get('revision','local'),
                          'tokenizer_files_sha256':{name:sha(folder/name) for name in names if (folder/name).exists()}}

    def __getattr__(self,name):
        return getattr(self.base,name)

    def __len__(self):
        return len(self.base)

    @property
    def backend_tokenizer(self):
        # The pinned tokenizer files, full vocabulary and special IDs identify
        # the partition. Runtime-dependent backend serialization is redundant
        # and can differ between supported Transformers versions.
        return None

    def __call__(self,*args,**kwargs):
        return self.base(*args,**kwargs)


def load_tokenizer(spec):
    tokenizer = AutoTokenizer.from_pretrained(spec['path'], local_files_only=True,
                                              trust_remote_code=spec.get('loader') == 'auto_remote', use_fast=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def model_path(spec):
    if spec.get('loader') != 'auto_remote':
        return spec['path']
    # Transformers 4.x derives a Python package from the local folder name;
    # MiniCPM4.1-8B contains a dot and breaks its relative imports. A local
    # alias fixes the import path without editing or duplicating model files.
    directory=HERE/'.runtime/model_paths'
    directory.mkdir(parents=True,exist_ok=True)
    name=re.sub(r'\W','_',spec['repo'])+'_'+spec['revision'][:12]
    alias=directory/name
    target=Path(spec['path']).resolve()
    if alias.is_symlink():
        if alias.resolve()!=target:raise ValueError('Model alias points to another checkpoint')
    elif alias.exists():
        raise ValueError('Refusing to replace an existing model alias path')
    else:
        alias.symlink_to(target,target_is_directory=True)
    return str(alias)


def model_config(spec):
    return AutoConfig.from_pretrained(model_path(spec), local_files_only=True,
                                     trust_remote_code=spec.get('loader') == 'auto_remote')


def vocab_size(config):
    return getattr(config, 'text_config', config).vocab_size


def load_model(spec, device='cuda'):
    options = dict(local_files_only=True, dtype=torch.bfloat16,
                   attn_implementation='eager')
    if spec.get('loader') == 'qwen3_5':
        from transformers import Qwen3_5ForConditionalGeneration
        cls = Qwen3_5ForConditionalGeneration
    elif spec.get('loader') == 'mistral3':
        from transformers import Mistral3ForConditionalGeneration
        cls = Mistral3ForConditionalGeneration
    else:
        cls = AutoModelForCausalLM
        options['trust_remote_code'] = spec.get('loader') == 'auto_remote'
    model = cls.from_pretrained(model_path(spec), **options).to(device).eval()
    if model.get_output_embeddings().weight.shape[0] != vocab_size(model.config):
        raise ValueError('Output embedding rows disagree with text vocabulary')
    return model


def prompt_ids(tokenizer, group, cfg):
    content = cfg['instruction'].strip() + '\n\n' + group['prompt']
    ids = tokenizer.apply_chat_template([{'role': 'user', 'content': content}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False)
    if isinstance(ids, Mapping):
        ids = ids['input_ids']
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    if not isinstance(ids,list) or not ids or not all(isinstance(i,int) and i>=0 for i in ids):
        raise ValueError('Chat template did not return a nonempty integer token sequence')
    if len(ids) > cfg['max_prompt_tokens']:
        raise ValueError('Complete task input exceeds the locked prompt-token budget')
    return ids


def prompt_text(tokenizer, group, cfg):
    return tokenizer.decode(prompt_ids(tokenizer, group, cfg), skip_special_tokens=False)


def make_watermark(name, variant, h=None, model=None, tokenizer=None, device='cpu', cfg=None):
    cfg = cfg or protocol()
    spec = cfg['models'][name]
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(spec)
    config = model.config if model is not None else model_config(spec)
    tc = TransformersConfig(model, PartitionTokenizer(tokenizer,spec), vocab_size=vocab_size(config), device=device)
    book = json.loads((HERE/'data/manifest.json').read_text())['codebooks'][str(h or cfg['active_bits'])]
    if variant == 'prefix':
        cls, config_cls = ColorFPPrefix, ColorFPPrefixConfig
    elif (h or cfg['active_bits']) == (cfg['num_bits'] + 1) // 2:
        cls, config_cls = ColorFP, ColorFPConfig
    else:
        cls, config_cls = ColorFPFlexible, ColorFPFlexibleConfig
    settings = dict(num_bits=cfg['num_bits'], fingerprint=book[name],
                    fingerprint_registry={name: book[name]}, num_models=1,
                    delta=cfg['delta'], hash_key=cfg['partition_seed'],
                    z_threshold=4., min_tokens=cfg['min_detection_tokens'],
                    exclude_special_tokens=True, temperature_inner=cfg['temperature'])
    if config_cls != ColorFPConfig:
        settings['effective_bits'] = h or cfg['active_bits']
    if variant == 'prefix':
        settings.update(context_width=cfg['context_width'], partition_cache_size=cfg['prefix_partition_cache_size'])
    return cls(config_cls(transformers_config=tc, **settings))


def validate_tokenizer(name, cfg=None):
    cfg = cfg or protocol()
    tokenizer = load_tokenizer(cfg['models'][name])
    watermark = make_watermark(name, 'fixed', tokenizer=tokenizer, cfg=cfg)
    template = prompt_text(tokenizer, {'prompt': 'Research on text provenance requires careful experiments.'}, cfg)
    return {'model': name, 'tokenizer_class': type(tokenizer).__name__,
            'tokenizer_size': len(tokenizer), 'text_vocab_size': watermark.config.vocab_size,
            'special_ids': len(tokenizer.all_special_ids), 'partition': watermark.utils.manifest,
            'prompt_template_sample': template, 'thinking_enabled': False}
