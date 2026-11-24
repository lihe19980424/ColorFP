"""Generate fixed ColorFP examples and export true token-color LaTeX subscripts."""
from provenance.paths import resolve_config
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM,GenerationConfig,LogitsProcessorList
from colorfp_experiments.data import atomic_json,fingerprint
from colorfp_experiments.run import load_tokenizer,make_watermark
from watermark.colorfp.colorfp import _ValidVocabularyProcessor

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'paper/qualitative_examples/colorfp_fixed_table4'
COLORS={0:('R','background','cfRed'),1:('G','green','cfGreen'),2:('B','blue','cfBlue'),
        3:('O','orange','cfOrange'),4:('Y','yellow','cfYellow'),5:('P','purple','cfPurple'),
        -1:('X','excluded special','cfGray')}
MODELS={'gpt2-xl':'GPT2-XL','gpt-j-6b':'GPT-J-6B','Llama-2-13b-chat-hf':'LLaMA2-13B-Chat',
        'vicuna-13b-v1.5':'Vicuna-13B-v1.5','alpaca-7b':'Alpaca-7B'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup():
    cfg=resolve_config(json.loads((ROOT/'colorfp_experiments/protocol.json').read_text()))
    params={'prompt':'Matt sat on the','setting':'5','seed':2026,'max_new_tokens':128,
            'temperature':1.,'top_k':0,'top_p':1.,'delta':cfg['delta'],'hash_key':cfg['hash_key'],
            'excerpt_tokens':36,'fingerprints':cfg['fingerprints']['5']}
    parent=ROOT/'baseline_experiments/dna_gpt/runs/poger5_k3_seed2026/manifest.json'
    manifest={'parameters':params,'code_sha256':sha(Path(__file__)),'core_sha256':sha(ROOT/'watermark/colorfp/colorfp.py'),
              'model_identities':json.loads(parent.read_text())['model_manifests'],
              'source_paper_sha256':sha(ROOT/'paper/samplepaper.tex'),
              'note':'Fresh real generations; one fixed predetermined sample per model, no outcome-based selection.'}
    manifest['run_id']=fingerprint(manifest);OUTPUT.mkdir(parents=True,exist_ok=True)
    path=OUTPUT/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Changed experiment identity; preserve old examples and choose another folder')
    atomic_json(path,manifest)
    return cfg,params,manifest


def annotate(ids,tokenizer,wm):
    result=[]
    for position,token_id in enumerate(ids):
        c=int(wm.utils.token_to_color[token_id]);symbol,color,_=COLORS[c]
        result.append({'position':position,'token_id':token_id,'tokenizer_piece':tokenizer.convert_ids_to_tokens(token_id),
               'decoded_piece':tokenizer.decode([token_id],skip_special_tokens=False,clean_up_tokenization_spaces=False),
               'color_id':c,'color_symbol':symbol,'color_name':color,
               'bias_applied':c>0 and wm.config.fingerprint[c-1]=='1',
               'logit_bias':wm.config.delta[c-1] if c>0 and wm.config.fingerprint[c-1]=='1' else 0.})
    return result


def generate(cfg,params,manifest):
    torch.set_num_threads(6)
    if not torch.cuda.is_available() or 'A800' not in torch.cuda.get_device_name(0):raise RuntimeError('Select local A800')
    for name,spec in cfg['models'].items():
        path=OUTPUT/'raw'/(name+'.json')
        if path.exists():
            if json.loads(path.read_text())['run_id']!=manifest['run_id']:raise ValueError('Stale example')
            continue
        started=time.monotonic();print('LOADING',name,flush=True)
        tokenizer=load_tokenizer(spec)
        model=AutoModelForCausalLM.from_pretrained(spec['path'],local_files_only=True,
                     torch_dtype=torch.float16,low_cpu_mem_usage=True).cuda().eval()
        wm=make_watermark(cfg,'5',name,tokenizer,model,'cuda')
        partition=json.loads((ROOT/f'colorfp_experiments/runs/poger_prefix50_seed2026/partitions/5/{name}.json').read_text())
        if wm.utils.partition_id!=partition['partition_id']:raise ValueError('Partition differs from established fixed implementation')
        seed=int(fingerprint([params['seed'],name,params['prompt']])[:8],16)
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        inputs=tokenizer(params['prompt'],return_tensors='pt').to('cuda')
        gc=GenerationConfig(do_sample=True,temperature=params['temperature'],top_k=params['top_k'],
              top_p=params['top_p'],max_new_tokens=params['max_new_tokens'],pad_token_id=tokenizer.pad_token_id,
              bos_token_id=tokenizer.bos_token_id,eos_token_id=model.generation_config.eos_token_id,
              num_beams=1,num_return_sequences=1,repetition_penalty=1.,use_cache=True)
        with torch.inference_mode():
            outputs=model.generate(**inputs,generation_config=gc,
                     logits_processor=LogitsProcessorList([_ValidVocabularyProcessor(wm.utils),wm.logits_processor]))
        ids=outputs[0,inputs.input_ids.shape[1]:].tolist()
        text=tokenizer.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        annotations=annotate(ids,tokenizer,wm)
        report={'run_id':manifest['run_id'],'model_id':name,'source_checkpoint':spec['path'],
                'prompt':params['prompt'],'fingerprint':cfg['fingerprints']['5'][name],
                'seed':seed,'text':text,'continuation_ids':ids,'tokens':annotations,
                'partition':wm.utils.manifest,'full_native_token_detection':wm.detect_watermark_tokens(torch.tensor(ids)),
                'seconds':time.monotonic()-started,'torch':str(torch.__version__),'device':torch.cuda.get_device_name(0)}
        atomic_json(path,report)
        print('GENERATED',name,'tokens',len(ids),'seconds',round(report['seconds'],1),flush=True)
        del model,wm;torch.cuda.empty_cache()


def escape(text):
    mapping={'\\':r'\textbackslash{}','{':r'\{','}':r'\}','%':r'\%','&':r'\&','#':r'\#',
             '$':r'\$','_':r'\_','^':r'\textasciicircum{}','~':r'\textasciitilde{}'}
    return ''.join(mapping.get(ch,ch) for ch in text)


def piece_latex(token):
    piece=token['decoded_piece']
    if token['tokenizer_piece'].startswith('▁') and not piece.startswith(' '):piece=' '+piece
    fallback='\ufffd' in piece or any(ord(c)>126 for c in piece)
    if fallback:piece=f'[id:{token["token_id"]}]'
    encoded=escape(piece).replace(' ',r'\ensuremath{\sqcup}').replace('\n',r'\ensuremath{\hookleftarrow}').replace('\t',r'\ensuremath{\sqcup\sqcup}')
    symbol,_,color=COLORS[token['color_id']]
    suffix=r'\mathrm{'+symbol+'}'+('^{+}' if token['bias_applied'] else '')
    return r'\cfQToken{'+color+'}{'+encoded+'}{'+suffix+'}',fallback


def audit_original(cfg):
    tokenizer=load_tokenizer(cfg['models']['gpt2-xl'])
    wm=make_watermark(cfg,'5','gpt2-xl',tokenizer)
    probe='in the park, in the wind.'
    ids=tokenizer.encode(probe,add_special_tokens=False)
    the=[{'position':i,'token_id':token_id,'tokenizer_piece':tokenizer.convert_ids_to_tokens(token_id),
          'fixed_color':COLORS[int(wm.utils.token_to_color[token_id])][0]} for i,token_id in enumerate(ids)
         if tokenizer.decode([token_id]).strip()=='the']
    if len(the)!=2 or the[0]['token_id']!=the[1]['token_id']:raise ValueError('Paper counterexample token identity not established')
    return {'probe_text':probe,'identical_tokens':the,'paper_displayed_colors':['B','G'],
        'contradiction':'The paper colors the identical GPT2 token in two colors within one fixed-partition sample.',
        'other_observations':['The five listed codewords (including the commented Alpaca row) each have three active bits; the codewords match current five-model configuration.',
          'Alpaca is commented out in the original table, although the surrounding text says five models.',
          'Color column should mean bias-enabled colors, not all colors allowed in the output.',
          'An inactive color can still be sampled and must keep its true color; background R must not mean every unbiased token.',
          'Fingerprint decoding uses full-sequence color statistics; short colored fragments alone cannot establish attribution.',
          'Arbitrary five-word phrase colors cannot be substituted for token-ID partition membership.',
          'Define h=ceil(k/2) for odd k; coding width need not equal number of models.']}


def render(cfg,params,manifest):
    rows=[json.loads((OUTPUT/'raw'/(name+'.json')).read_text()) for name in cfg['models']]
    audit=audit_original(cfg);atomic_json(OUTPUT/'ORIGINAL_TABLE4_AUDIT.json',audit)
    preamble=[r'\providecommand{\cfQToken}[3]{\ensuremath{\text{\textcolor{#1}{\ttfamily #2}}_{\textcolor{#1}{\scriptscriptstyle #3}}}\hspace{0.12em}\allowbreak}',
        r'\definecolor{cfGreen}{HTML}{2E7D32}',r'\definecolor{cfBlue}{HTML}{1565C0}',r'\definecolor{cfOrange}{HTML}{E65100}',
        r'\definecolor{cfYellow}{HTML}{8A6500}',r'\definecolor{cfPurple}{HTML}{6A1B9A}',r'\definecolor{cfRed}{HTML}{C62828}',r'\definecolor{cfGray}{HTML}{757575}']
    lines=[r'% Requires: amsmath,amssymb,booktabs,xcolor,array; no generated text was invented.',
        *preamble,r'\begin{table*}[t]',r'\centering\scriptsize',
        r"\caption{Qualitative examples reproduced with ColorFP(fixed), $k=5$ and $h=3$. The same unwatermarked prompt, ``Matt sat on the'', is used for all five models. Subscripts identify actual tokenizer-token colors; $+$ marks colors whose logits received bias.}",
        r'\label{tab:colorfp_qualitative_reproduced}',r'\setlength{\tabcolsep}{3pt}',r'\renewcommand{\arraystretch}{1.3}',
        r'\begin{tabular}{@{}p{0.12\textwidth}p{0.14\textwidth}p{0.17\textwidth}p{0.51\textwidth}@{}}',r'\toprule',
        r'UMF & Biased colors & Source model & Generated continuation (token subscripts) \\',r'\midrule']
    exports=[]
    for row in rows:
        visible=[t for t in row['tokens'] if t['color_id']>=0][:params['excerpt_tokens']]
        chunks=[];fallbacks=[]
        for t in visible:
            latex,fallback=piece_latex(t);chunks.append(latex)
            if fallback:fallbacks.append(t['position'])
        active=[COLORS[i+1][0] for i,b in enumerate(row['fingerprint']) if b=='1']
        cells=[r'\texttt{'+row['fingerprint']+'}',r'$\{'+','.join(r'\mathrm{'+c+'}' for c in active)+r'\}$',
               escape(MODELS[row['model_id']]),'\n'.join(chunks)+r'\,\ldots']
        lines+=[' & '.join(cells)+r' \\',r'\midrule']
        exports.append({'model_id':row['model_id'],'fingerprint':row['fingerprint'],'biased_colors':active,
           'shown_token_positions':[t['position'] for t in visible],'shown_tokens':visible,
           'unicode_byte_fallback_positions':fallbacks,'raw_record_sha256':sha(OUTPUT/'raw'/(row['model_id']+'.json'))})
    lines.pop()
    lines += [r'\bottomrule',r'\end{tabular}',r'\par\vspace{2pt}\begin{minipage}{\textwidth}\scriptsize',
      r'G/B/O/Y/P denote green/blue/orange/yellow/purple; R is the unbiassed background set. Inactive fingerprint colors retain their own colors and may still occur. X denotes an excluded special token and is omitted from the excerpt. $\sqcup$ denotes a token word-boundary/space marker; $\hookleftarrow$ denotes a newline. An [id:...] fragment preserves the identity of a token whose isolated byte decoding is not printable. Excerpts show the first 36 non-special continuation tokens; no selection by detection success or text quality is used. Color boundaries follow subword tokens and may occur inside a word. Attribution is a full-text statistical decision, not a claim that every colored fragment uniquely proves its source.',
      r'\end{minipage}',r'\end{table*}','']
    tex=ROOT/'paper/tables/colorfp_qualitative_examples.tex'
    tex.write_text('\n'.join(lines).replace('unbiassed','unbiased'))
    atomic_json(OUTPUT/'examples.json',{'run_id':manifest['run_id'],'examples':exports})
    preview=[r'\documentclass{article}',r'\usepackage[T1]{fontenc}',r'\usepackage[a4paper,landscape,margin=15mm]{geometry}',
             r'\usepackage{amsmath,amssymb,booktabs,xcolor,array}',r'\pagestyle{empty}',r'\begin{document}',
             r'\input{../../tables/colorfp_qualitative_examples.tex}',r'\end{document}','']
    (OUTPUT/'preview.tex').write_text('\n'.join(preview))
    md=['# ColorFP(fixed) Table 4：真实生成例子','','共同输入：`Matt sat on the`。k=5，h=ceil(5/2)=3，delta=2，固定种子分区。',
        '这些是新生成的实例，不能声称复现了论文中未经发布的原始句子。正文没有人为编辑，生成失败或归因失败也不替换样例。','']
    for row in rows:
        md += [f'## {MODELS[row["model_id"]]}',f'编码：`{row["fingerprint"]}`；激活颜色：'+', '.join(COLORS[i+1][1] for i,b in enumerate(row['fingerprint']) if b=='1')+'。','',
               row['prompt']+' **[生成正文开始]** '+row['text'],'',
               '完整生成 token 的原生检测状态（默认阈值4，仅诊断，未针对这个叙事提示词校准，不等于跨 tokenizer 的盲归因）：`'+row['full_native_token_detection']['status']+'`。','']
    md += ['## 与原表表达的一致性','','编码与激活颜色对应关系一致；表格中每行3个1符合奇数向上取整的半数编码。',
         '原表的 token 着色没有遵守固定分区的一致性，具体反例及建议见 TABLE4_CONSISTENCY.md。','']
    (OUTPUT/'EXAMPLES.md').write_text('\n'.join(md))
    print('EXPORTED',tex,flush=True)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--render-only',action='store_true');a=p.parse_args()
    if a.render_only:
        cfg=resolve_config(json.loads((ROOT/'colorfp_experiments/protocol.json').read_text()))
        manifest=json.loads((OUTPUT/'manifest.json').read_text());params=manifest['parameters']
        if cfg['fingerprints']['5']!=params['fingerprints']:raise ValueError('Changed codebook')
        if sha(ROOT/'watermark/colorfp/colorfp.py')!=manifest['core_sha256']:raise ValueError('Changed core algorithm')
    else:
        cfg,params,manifest=setup();generate(cfg,params,manifest)
    render(cfg,params,manifest)
    atomic_json(OUTPUT/'render_manifest.json',{'renderer_sha256':sha(Path(__file__)),'generation_manifest_sha256':sha(OUTPUT/'manifest.json'),
             'table_sha256':sha(ROOT/'paper/tables/colorfp_qualitative_examples.tex'),
             'note':'Formatting-only export; raw generation records and their code identity remain preserved.'})

if __name__=='__main__':main()
