"""ColorFP prefix partitioning and explicit constant-weight ablation configs.

The established ColorFP(fixed) core remains unchanged. Prefix partitions use
SHA256(key, last context_width token IDs) followed by the same CPU permutation
and 2k alternating color/background segments as fixed ColorFP.
"""
from collections import OrderedDict
from math import comb,sqrt
from pathlib import Path

import torch
from transformers import LogitsProcessor

from watermark.colorfp.colorfp import (ColorFP,ColorFPConfig,ColorFPUtils,
    ColorFPLogitsProcessor,_ValidVocabularyProcessor,_digest,_positive_int)


class ColorFPFlexibleConfig(ColorFPConfig):
    """Explicit h parameter for experiments; production ColorFP still uses ceil(k/2)."""
    @property
    def algorithm_name(self):return 'ColorFPFlexible'

    def __init__(self,algorithm_config_path=None,transformers_config=None,**kwargs):
        super().__init__(algorithm_config_path or Path(__file__).resolve().parents[2]/'config/ColorFPFlexible.json',transformers_config,**kwargs)

    def validate_fingerprint(self,fingerprint):
        h=self.config_dict.get('effective_bits',(self.num_bits+1)//2)
        _positive_int(h,'effective_bits')
        if h>self.num_bits:raise ValueError('effective_bits cannot exceed num_bits')
        if not isinstance(fingerprint,str) or len(fingerprint)!=self.num_bits or set(fingerprint)-{'0','1'}:
            raise ValueError('fingerprint must be binary and have num_bits characters')
        if fingerprint.count('1')!=h:raise ValueError('fingerprint weight must equal effective_bits')
        return fingerprint

    def initialize_parameters(self):
        super().initialize_parameters()
        self.effective_bits=self.config_dict.get('effective_bits',(self.num_bits+1)//2)
        if self.num_models>comb(self.num_bits,self.effective_bits):raise ValueError('Too many constant-weight fingerprints')


class ColorFPPrefixConfig(ColorFPFlexibleConfig):
    @property
    def algorithm_name(self):return 'ColorFPPrefix'

    def __init__(self,algorithm_config_path=None,transformers_config=None,**kwargs):
        super().__init__(algorithm_config_path or Path(__file__).resolve().parents[2]/'config/ColorFPPrefix.json',transformers_config,**kwargs)

    def initialize_parameters(self):
        super().initialize_parameters()
        self.context_width=_positive_int(self.config_dict.get('context_width',1),'context_width')
        self.partition_cache_size=_positive_int(self.config_dict.get('partition_cache_size',32),'partition_cache_size')


class ColorFPPrefixUtils(ColorFPUtils):
    def __init__(self,config):
        super().__init__(config)
        self.eligible_ids=torch.nonzero(self.token_to_color>=0).flatten()
        self._partitions=OrderedDict()
        self.partition_id=_digest({'version':'colorfp-prefix-v1','tokenizer_id':self.tokenizer_id,
              'hash_key':config.hash_key,'context_width':config.context_width,'num_bits':config.num_bits,
              'color_sizes':self.color_sizes,'torch_version':str(torch.__version__)})
        self.manifest={**self.manifest,'version':'colorfp-prefix-v1','partition_id':self.partition_id,
             'hash_key':config.hash_key,'context_width':config.context_width,
             'standalone_detection':'Skip first context_width tokens; no unknown prompt context is invented.'}

    def partition(self,context):
        context=tuple(int(i) for i in context)
        if len(context)!=self.config.context_width:raise ValueError('Incorrect context width')
        if any(i<0 or i>=self.vocab_size for i in context):raise ValueError('Context token out of vocabulary')
        if context in self._partitions:
            self._partitions.move_to_end(context);return self._partitions[context]
        seed=int(_digest([self.config.hash_key,list(context)])[:16],16)%(2**63)
        rng=torch.Generator(device='cpu').manual_seed(seed)
        shuffled=self.eligible_ids[torch.randperm(len(self.eligible_ids),generator=rng)]
        mapping=torch.full((self.vocab_size,),-1,dtype=torch.long)
        n=len(shuffled);parts=2*self.config.num_bits;offset=0
        for index in range(parts):
            size=n//parts+int(index<n%parts)
            mapping[shuffled[offset:offset+size]]=index//2+1 if index%2==0 else 0
            offset+=size
        self._partitions[context]=mapping
        if len(self._partitions)>self.config.partition_cache_size:self._partitions.popitem(last=False)
        return mapping

    def score_sequence(self,input_ids):
        ids=torch.as_tensor(input_ids,device='cpu')
        if ids.ndim!=1 or (ids.numel() and ids.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64,torch.uint8)):
            raise ValueError('score_sequence expects a one-dimensional integer sequence')
        ids=ids.long()
        if len(ids) and (ids.min()<0 or ids.max()>=self.vocab_size):raise ValueError('Token out of vocabulary')
        width=self.config.context_width;flags=[-1]*len(ids)
        for i in range(width,len(ids)):
            flags[i]=int(self.partition(ids[i-width:i].tolist())[int(ids[i])])
        counts=torch.bincount(torch.tensor([f for f in flags if f>=0],dtype=torch.long),minlength=self.config.num_bits+1).tolist()
        total=sum(counts);enough=total>=self.config.min_tokens
        z=[(n-total*g)/sqrt(total*g*(1-g)) for n,g in zip(counts[1:],self.gamma)] if enough else [None]*self.config.num_bits
        return {'num_tokens':total,'num_ignored_tokens':len(ids)-total,'num_context_skipped':min(width,len(ids)),
            'color_counts':counts[1:],'background_count':counts[0],'gamma':list(self.gamma),
            'z_scores':z,'sufficient_evidence':enough},flags


class ColorFPPrefixLogitsProcessor(LogitsProcessor):
    def __init__(self,config,utils):self.config=config;self.utils=utils

    def __call__(self,input_ids,scores):
        if scores.ndim!=2 or scores.shape[1]!=self.utils.vocab_size:raise ValueError('Invalid logits width')
        if input_ids.shape[1]<self.config.context_width:return scores
        contexts=input_ids[:,-self.config.context_width:].detach().cpu().tolist()
        biases=[]
        color_bias=torch.tensor([0.]+[d*int(bit) for d,bit in zip(self.config.delta,self.config.fingerprint)])
        for context in contexts:
            mapping=self.utils.partition(context)
            biases.append(color_bias[mapping.clamp_min(0)])
        return scores+torch.stack(biases).to(device=scores.device,dtype=scores.dtype)


class ColorFPFlexible(ColorFP):
    """Fixed ColorFP with an explicit constant-weight codebook for ablations."""
    def __init__(self,algorithm_config=None,transformers_config=None,**kwargs):
        config=algorithm_config if isinstance(algorithm_config,ColorFPFlexibleConfig) else ColorFPFlexibleConfig(algorithm_config,transformers_config,**kwargs)
        super().__init__(config)


class ColorFPPrefix(ColorFP):
    def __init__(self,algorithm_config=None,transformers_config=None,**kwargs):
        self.config=algorithm_config if isinstance(algorithm_config,ColorFPPrefixConfig) else ColorFPPrefixConfig(algorithm_config,transformers_config,**kwargs)
        self.utils=ColorFPPrefixUtils(self.config)
        self.logits_processor=ColorFPPrefixLogitsProcessor(self.config,self.utils)
        self._valid_vocabulary_processor=_ValidVocabularyProcessor(self.utils)
        self._models_by_fingerprint={fp:name for name,fp in self.config.fingerprint_registry.items()}
