"""Generate and score answers from saved retrieval results, never from gold evidence."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import json
from pathlib import Path
import re
import statistics
import string
from rag import generate, SYSTEM


def normalize_answer(text):
    text=text.lower()
    text=''.join(c for c in text if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b',' ',text).split())


def answer_scores(prediction,truth):
    p,g=normalize_answer(prediction),normalize_answer(truth)
    em=int(p==g)
    if p in ('yes','no','noanswer') or g in ('yes','no','noanswer'):
        return {'em':em,'f1':float(em)}
    pt,gt=p.split(),g.split()
    common=sum((Counter(pt)&Counter(gt)).values())
    f1=2*common/(len(pt)+len(gt)) if common else float(not pt and not gt)
    return {'em':em,'f1':f1}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retrieval-results',type=Path,required=True)
    parser.add_argument('--generation-config',type=Path,default=Path(__file__).parent/'generation.json')
    parser.add_argument('--output',type=Path,default=Path(__file__).parent/'runs'/'rag-qwen37')
    parser.add_argument('--questions',type=int,default=10)
    args=parser.parse_args()
    retrieval=json.loads(args.retrieval_results.read_text(encoding='utf-8'))
    config=json.loads(args.generation_config.read_text(encoding='utf-8'))
    if not 1<=args.questions<=len(retrieval['queries']):
        parser.error('invalid question count')
    args.output.mkdir(parents=True,exist_ok=True)
    checkpoint=args.output/'checkpoint.jsonl'
    previous={}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding='utf-8').splitlines():
            row=json.loads(line)
            if 'generation' in row:
                previous[row['request_hash']]=row
    queries=[]
    for number,question in enumerate(retrieval['queries'][:args.questions]):
        def run(group):
            request_hash=hashlib.sha256(json.dumps([SYSTEM,config,question['question'],group['hits']],sort_keys=True).encode()).hexdigest()
            if request_hash in previous:
                row=dict(previous[request_hash])
            else:
                row={'index_id':group['index_id'],'name':group['name'],'request_hash':request_hash}
                try:
                    row['generation']=generate(question['question'],group['hits'],config)
                except Exception as exc:
                    row['error']=str(exc)
            prediction=row.get('generation',{}).get('answer','')
            row['scores']=answer_scores(prediction,question['answer'])
            return row
        with ThreadPoolExecutor(max_workers=3) as executor:
            groups=list(executor.map(run,question['results']))
        with checkpoint.open('a',encoding='utf-8') as out:
            for row in groups:
                out.write(json.dumps(row,ensure_ascii=False)+'\n')
        queries.append({'id':question['id'],'question':question['question'],'answer':question['answer'],'results':groups})
        print(f'Generated {number+1}/{args.questions} questions',flush=True)
    metrics=[]
    for position,original in enumerate(queries[0]['results']):
        groups=[q['results'][position] for q in queries]
        metrics.append({'name':original['name'],'em':statistics.mean(g['scores']['em'] for g in groups),
                        'f1':statistics.mean(g['scores']['f1'] for g in groups),
                        'errors':sum('error' in g for g in groups),
                        'abstentions':sum(g.get('generation',{}).get('insufficient_evidence',False) for g in groups)})
    result={'protocol':{'generation':config,'thinking':False,'temperature':0,'max_tokens':512,'system_prompt':SYSTEM,
                        'questions':args.questions,'selection':'first N of fixed-seed retrieval evaluation order',
                        'truncated_output_policy':'One compact retry with the same 512-token budget; marked per response',
                        'retrieval_results_sha256':hashlib.sha256(args.retrieval_results.read_bytes()).hexdigest(),
                        'gold_in_generation_input':False,'metric_note':'Normalized short-answer EM and token F1; errors scored zero; not official full-dataset evaluation'},
            'metrics':metrics,'queries':queries}
    (args.output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    esc=lambda x:html.escape(str(x))
    rows=''.join(f"<tr><td>{esc(m['name'])}</td><td>{m['em']:.1%}</td><td>{m['f1']:.1%}</td><td>{m['errors']}</td><td>{m['abstentions']}</td></tr>" for m in metrics)
    cases=[]
    for q in queries:
        groups=[]
        for g in q['results']:
            a=g.get('generation',{})
            sources=''.join(f"<details><summary>[{s['number']}] {esc(s['title'])}</summary><p>{esc(s['text'])}</p></details>" for s in a.get('sources',[]))
            groups.append(f"<div><h3>{esc(g['name'])}</h3><p>{esc(g.get('error') or a.get('answer') or '证据不足')}</p><p>{esc(a.get('explanation',''))}</p><p>EM {g['scores']['em']} · F1 {g['scores']['f1']:.2f}</p>{sources}</div>")
        cases.append(f"<article><h2>{esc(q['question'])}</h2><p>标准答案：{esc(q['answer'])}</p><div class=grid>{''.join(groups)}</div></article>")
    (args.output/'report.html').write_text('''<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Qwen3.7 RAG 答案评估</title><style>body{font:15px system-ui;max-width:1300px;margin:30px auto;padding:20px;background:#f4f7fb;color:#22334c}table{border-collapse:collapse;background:white;width:100%}td,th{padding:15px;text-align:left;border-bottom:1px solid #ddd}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:24px}article{background:white;padding:24px;margin:20px 0;border-radius:12px}p{line-height:1.8;overflow-wrap:anywhere}details{margin:10px 0}summary{cursor:pointer;color:#2461ae}@media(max-width:850px){.grid{grid-template-columns:1fr}}</style><h1>Qwen3.7-Plus · RAG 答案评估</h1>'''+
        f"<p>固定前 {args.questions} 个问题；三组使用同一个生成模型与提示词，仅输入已保存的 Top-K 检索结果。答案与标准证据未传入生成模型。</p>"+
        '<p>EM 与 token F1 衡量短答案文本匹配，不证明引用内容正确。引用编号只做范围校验；小样本结果不能代表全数据集成绩。错误计零分，弃答单独计数。</p><table><tr><th>检索模型</th><th>答案 EM</th><th>答案 F1</th><th>错误数</th><th>弃答数</th></tr>'+rows+'</table>'+''.join(cases)+'</html>',encoding='utf-8')
    print(json.dumps(metrics,ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
