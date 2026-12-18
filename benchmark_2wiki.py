"""Reproducible pooled-corpus 2Wiki retrieval smoke benchmark (not full-wiki QA)."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import random
import statistics
import time
import urllib.request
from app import Store

DATASET = 'framolfese/2WikiMultihopQA'
UPSTREAM = 'https://github.com/Alab-NII/2wikimultihop'


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def context_pairs(row):
    context = row['context']
    return list(zip(context['title'], context['sentences'])) if isinstance(context, dict) else context


def paragraph_id(title, sentences):
    return hashlib.sha256(json.dumps([title,sentences],ensure_ascii=False).encode()).hexdigest()


def prepare(rows):
    documents, questions = {}, []
    for row in rows:
        by_title = {}
        for title, sentences in context_pairs(row):
            ident = paragraph_id(title,sentences)
            documents[ident] = {'id':ident,'title':title,'text':title+'\n'+' '.join(sentences),
                                'source':'2WikiMultihopQA / validation / '+ident}
            by_title.setdefault(title,set()).add(ident)
        facts = row['supporting_facts']
        titles = facts['title'] if isinstance(facts,dict) else [f[0] for f in facts]
        gold = set()
        for title in titles:
            if title not in by_title or len(by_title[title]) != 1:
                raise ValueError('Missing or ambiguous support paragraph: '+title)
            gold.update(by_title[title])
        if not gold:
            raise ValueError('No supporting paragraphs')
        questions.append({'id':row.get('id',row.get('_id')),'question':row['question'],
                          'answer':row['answer'],'type':row['type'],'gold_doc_ids':sorted(gold),
                          'gold_titles':sorted(set(titles)),'evidences':row['evidences']})
    return documents,questions


def score(hits, gold, k):
    # Deduplicate paragraph IDs: several chunks may refer to the same paragraph.
    found = {h['doc_id'] for h in hits[:k]} & set(gold)
    return {'recall':len(found)/len(set(gold)),'all_support':int(found==set(gold))}


def render_report(result, target):
    esc=lambda value: html.escape(str(value))
    rows=''.join('<tr>'+''.join(f'<td>{esc(v)}</td>' for v in [m['name'],
                 f"{m['recall@5']:.1%}",f"{m['all_support@5']:.1%}",
                 f"{m['recall@10']:.1%}",f"{m['all_support@10']:.1%}",
                 f"{m['mean_ms']:.1f}"] )+'</tr>' for m in result['metrics'])
    cases=[]
    for case in result['queries'][:8]:
        columns=[]
        for group in case['results']:
            hits=''.join(f"<li class={'gold' if h['doc_id'] in case['gold_doc_ids'] else 'other'}>"
                         f"{esc(h['title'])} · {h['score']:.3f}"+
                         (' · 支持段落' if h['doc_id'] in case['gold_doc_ids'] else '')+'</li>'
                         for h in group['hits'])
            columns.append(f"<div><h4>{esc(group['name'])}</h4><ol>{hits}</ol></div>")
        edges=''.join(f'<li>{esc(s)} → <b>{esc(p)}</b> → {esc(o)}</li>' for s,p,o in case['evidences'])
        cases.append(f"<article><h3>{esc(case['question'])}</h3><p>标准答案：{esc(case['answer'])}</p>"
                     f"<p>支持段落：{esc(', '.join(case['gold_titles']))}</p><ul>{edges}</ul>"
                     f"<div class=grid>{''.join(columns)}</div></article>")
    meta=result['protocol']
    description = ('这是离线词法基线测试。' if all(m['kind'] in ('char','word') for m in result['metrics'])
                   else '这是嵌入检索对比测试，不包含生成答案。')
    target.write_text('''<!doctype html><html lang=zh-CN><meta charset=utf-8>
    <meta name=viewport content="width=device-width,initial-scale=1"><title>2Wiki 检索测试</title>
    <style>body{font:16px system-ui;max-width:1150px;margin:40px auto;padding:0 24px;background:#f4f7fb;color:#24324a}
    h1{color:#163d78}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;padding:14px;border-bottom:1px solid #ddd}
    article{background:white;padding:24px;margin:22px 0;border-radius:12px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:24px}
    li{line-height:1.9}.gold{color:#0b7b4b;font-weight:bold}p{line-height:1.8}@media(max-width:700px){.grid{grid-template-columns:1fr}table{font-size:12px}}</style>
    <h1>2WikiMultihopQA · 共享语料检索测试</h1>
    <p>'''+description+'''绿色表示检索到标准支持段落；关系链为评估标注，不是系统预测。</p>'''+
    f"<p>语料样本 {meta['pool_examples']} · 去重段落 {meta['paragraphs']} · 文本块 {meta['chunks_per_index']} · 评估问题 {meta['eval_questions']} · seed {meta['seed']}<br>"
    f"分块 {meta['chunk_size']} 字符，重叠 {meta['overlap']} 字符。Top-K 按块计数，召回按去重支持段落计数。耗时含编码、SQLite 向量读取与相似度计算。</p>"+
    '<table><tr><th>基线</th><th>Recall@5</th><th>全部命中@5</th><th>Recall@10</th><th>全部命中@10</th><th>平均 ms</th></tr>'+rows+'</table>'+
    '<p>该测试不等同于官方 full-wiki 或每题独立候选集成绩。Recall 是逐题支持段落召回率的平均值；全部命中率要求找齐该题全部支持段落。没有计算句子级证据指标或答案准确率。</p>'+
    f'<p>来源：<a href="{UPSTREAM}">原始项目</a> · <a href="https://huggingface.co/datasets/{DATASET}">格式转换镜像</a>。完整样本、协议、指标和查询结果见同目录 JSON。</p>'+
    '<h2>固定抽样顺序中的前 8 个问题</h2>'+''.join(cases)+'</html>',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'runs'/'2wiki-smoke')
    parser.add_argument('--pool',type=int,default=300)
    parser.add_argument('--questions',type=int,default=60)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--models',type=Path,help='模型配置 JSON；未设置时使用离线基线')
    parser.add_argument('--source',type=Path,help='现有 source_rows.json 缓存')
    args=parser.parse_args()
    if not 1<=args.questions<=args.pool<=1000:
        parser.error('require 1 <= questions <= pool <= 1000')
    configured=None
    if args.models:
        configured=json.loads(args.models.read_text(encoding='utf-8'))
        if not 1<=len(configured)<=4:
            parser.error('model config requires 1–4 models')
        for model in configured:
            config=model['config']
            if config['kind']=='api' and config.get('key_env') and not os.getenv(config['key_env']):
                parser.error('Missing API key environment variable: '+config['key_env'])
    args.output.mkdir(parents=True,exist_ok=True)
    db_path=args.output/'benchmark.db'
    if db_path.exists():
        parser.error('output database already exists; choose a fresh --output directory')
    cache=args.output/'source_rows.json'
    if args.source or cache.exists():
        rows=json.loads((args.source or cache).read_text(encoding='utf-8'))
        if len(rows)!=args.pool:
            parser.error('cached source row count differs from --pool')
        if args.source:
            cache.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    else:
        rows=[]
        for offset in range(0,args.pool,100):
            length=min(100,args.pool-offset)
            url=f'https://datasets-server.huggingface.co/rows?dataset=framolfese%2F2WikiMultihopQA&config=default&split=validation&offset={offset}&length={length}'
            batch=get_json(url)
            if len(batch['rows'])!=length:
                raise ValueError('Unexpected source batch size')
            if any(r.get('truncated_cells') for r in batch['rows']):
                raise ValueError('Source contains truncated cells')
            rows.extend(r['row'] for r in batch['rows'])
            print(f'Downloaded {len(rows)} examples',flush=True)
        cache.write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
    documents,questions=prepare(rows)
    selected=random.Random(args.seed).sample(questions,args.questions)
    # A fresh isolated database: do not replace the user's working corpus.
    store=Store(db_path)
    if args.models:
        with store.connect() as db:
            db.execute('DELETE FROM models')
        for model in configured:
            store.model(model)
    with store.connect() as db:
        db.executemany('INSERT INTO documents VALUES(:id,:title,:source,:text)',sorted(documents.values(),key=lambda x:x['id']))
    models=store.state()['models']
    ids=[]
    for model in models:
        print('Building '+model['config']['kind'],flush=True)
        started=time.perf_counter()
        ids.append(store.build({'model_id':model['id'],'name':model['name'],'size':1000,'overlap':100})['id'])
        model['build_seconds']=time.perf_counter()-started
    # Warm the query encoder; exclude first-use model initialization from query latency.
    from app import embed
    for model in models:
        embed(model['config'],[selected[0]['question']],query=True)
    results=[]
    for i,question in enumerate(selected):
        comparison=store.compare({'question':question['question'],'index_ids':ids,'k':10})
        for group in comparison['results']:
            group['evaluation']={str(k):score(group['hits'],question['gold_doc_ids'],k) for k in (5,10)}
        results.append({**question,'results':comparison['results']})
        if (i+1)%10==0:
            print(f'Evaluated {i+1}/{len(selected)}',flush=True)
    metrics=[]
    for position,model in enumerate(models):
        groups=[r['results'][position] for r in results]
        metric={'kind':model['config']['kind'],'name':model['name'],'build_seconds':model['build_seconds'],'mean_ms':statistics.mean(g['elapsed_ms'] for g in groups)}
        for k in (5,10):
            metric[f'recall@{k}']=statistics.mean(g['evaluation'][str(k)]['recall'] for g in groups)
            metric[f'all_support@{k}']=statistics.mean(g['evaluation'][str(k)]['all_support'] for g in groups)
        metrics.append(metric)
    state=store.state()
    output={'protocol':{'dataset':DATASET,'upstream':UPSTREAM,'split':'validation','sampling':'first N examples pooled, fixed-seed random evaluation subset',
                        'pool_examples':len(rows),'paragraphs':len(documents),'eval_questions':len(selected),'seed':args.seed,
                        'chunk_size':1000,'overlap':100,'chunks_per_index':state['indexes'][0]['count'],
                        'source_sha256':hashlib.sha256(cache.read_bytes()).hexdigest(),
                        'model_configs':[m['config'] for m in models],
                        'answer_generation':False,'gold_evidence_used_for_retrieval':False,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},
            'metrics':metrics,'queries':results}
    (args.output/'results.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    render_report(output,args.output/'report.html')
    print(json.dumps({'protocol':output['protocol'],'metrics':metrics},ensure_ascii=True,indent=2),flush=True)


if __name__=='__main__':
    main()
