"""Test real GPU batching/alignment with tiny random proxy architectures.

This checks implementation, not detection quality. No synthetic F1 is reported.
"""
from provenance.paths import resource_path
from pathlib import Path
import json

import numpy as np
import torch
from transformers import (AutoTokenizer, LlamaTokenizer, GPTNeoConfig,
                          GPTNeoForCausalLM, LlamaConfig, LlamaForCausalLM)

from colorfp_experiments.data import atomic_json
from .features import align, upstream_alignment


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available() and "A800" in torch.cuda.get_device_name(0)
    texts = ["Hello world. This is a test.", "Café 世界 😀 with  two spaces\nand a tab\tend."]
    reports = []
    for kind in ("gpt", "llama"):
        torch.manual_seed(2026)
        if kind == "gpt":
            tokenizer = AutoTokenizer.from_pretrained(resource_path('${MODEL_ROOT}/gpt-neo-2.7B'), local_files_only=True)
            model = GPTNeoForCausalLM(GPTNeoConfig(vocab_size=len(tokenizer), hidden_size=32,
                  num_layers=1, num_heads=4, intermediate_size=64, attention_types=[[["global"],1]]))
        else:
            tokenizer = LlamaTokenizer.from_pretrained(resource_path('${MODEL_ROOT}/llama-7b'), local_files_only=True, legacy=True)
            model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=32,
                  num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4, intermediate_size=64))
        tokenizer.padding_side="right"; tokenizer.pad_token=tokenizer.eos_token
        model=model.to(device="cuda",dtype=torch.float16).eval()
        encoded=tokenizer(texts,padding=True,return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits=model(**encoded,use_cache=False).logits
            losses=torch.nn.functional.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),
                      encoded.input_ids[:,1:].reshape(-1),reduction="none").reshape(len(texts),-1)
        differences=[]
        for i,text in enumerate(texts):
            single=tokenizer(text,return_tensors="pt").to("cuda")
            with torch.inference_mode():
                out=model(**single,use_cache=False).logits
                expected=torch.nn.functional.cross_entropy(out[0,:-1].float(),single.input_ids[0,1:],reduction="none")
            n=single.input_ids.shape[1]
            np.testing.assert_allclose(losses[i,:n-1].cpu(),expected.cpu(),atol=0.002,rtol=0)
            result=align(text,single.input_ids[0].cpu().tolist(),expected.cpu().tolist(),tokenizer,kind)
            assert np.isfinite(result['word_nll']).all()
            # Compare to the unchanged official end-to-end PPL calculator.
            upstream=upstream_alignment()
            if kind=='gpt':
                from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
                calc=upstream.BBPETokenizerPPLCalc(bytes_to_unicode(),model,tokenizer,'cuda')
            else:calc=upstream.SPLlamaTokenizerPPLCalc(model,tokenizer,'cuda')
            with torch.inference_mode(): original=calc.forward_calc_ppl(text)
            assert result['begin_word']==original[1]
            np.testing.assert_allclose(result['word_nll'],original[2],atol=0.02,rtol=0)
            differences.append(float(np.max(np.abs(np.asarray(result['word_nll'])-original[2]))))
        reports.append({'architecture':kind,'batch_matches_single':True,'official_alignment_matches':True,
                        'max_nll_difference_from_upstream_fp16':max(differences)})
        del model,encoded,logits,losses
        torch.cuda.empty_cache()
    atomic_json(Path(__file__).parent/'logs/gpu_smoke.json',{'device':torch.cuda.get_device_name(0),
                'torch':str(torch.__version__),'reports':reports,'random_tiny_models_not_experiment_scores':True})
    print(json.dumps(reports,indent=2))


if __name__=='__main__':main()
