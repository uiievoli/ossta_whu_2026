"""Post-retrieval evidence annotations. Never imported by retrieval or generation."""
import json
from pathlib import Path
from benchmark_2wiki import paragraph_id, context_pairs


def normalized_question(text):
    return ' '.join(text.casefold().split())


class EvidenceView:
    def __init__(self, source, saved):
        self.rows=[]
        self.saved=None
        if Path(source).exists():
            self.rows=json.loads(Path(source).read_text(encoding='utf-8'))
        if Path(saved).exists():
            self.saved=json.loads(Path(saved).read_text(encoding='utf-8'))
        self.by_question={normalized_question(row['question']):row for row in self.rows}

    def cases(self):
        return [{'id':q['id'],'question':q['question']} for q in (self.saved or {}).get('queries',[])
                if normalized_question(q['question']) in self.by_question]

    def annotate(self, result, store):
        row=self.by_question.get(normalized_question(result['question']))
        if not row:
            return {'matched':False,'message':'该问题未精确匹配已导入的 2Wiki 标注；不推测标准证据。'}
        facts=row['supporting_facts']
        pairs=list(zip(facts['title'],facts['sent_id'])) if isinstance(facts,dict) else facts
        gold=[]
        with store.connect() as db:
            for title,sentences in context_pairs(row):
                indexes=sorted(set(i for t,i in pairs if t==title))
                if not indexes:
                    continue
                ident=paragraph_id(title,sentences)
                text=title+'\n'+' '.join(sentences)
                current=db.execute('SELECT text FROM documents WHERE id=?',(ident,)).fetchone()
                ranges=[]
                offset=len(title)+1
                for index,sentence in enumerate(sentences):
                    if index in indexes:
                        ranges.append({'start':offset,'end':offset+len(sentence),'text':sentence,'sentence_index':index})
                    offset+=len(sentence)+1
                if len(ranges)!=len(indexes):
                    return {'matched':False,'message':'支持句标注与正文不一致，已停止标注。'}
                segments=[]
                cursor=0
                for span in ranges:
                    segments.extend([{'text':text[cursor:span['start']],'support':False},
                                     {'text':text[span['start']:span['end']],'support':True}])
                    cursor=span['end']
                segments.append({'text':text[cursor:],'support':False})
                gold.append({'doc_id':ident,'title':title,'text':text,'supporting_sentences':ranges,
                             'segments':segments,'available':bool(current and current['text']==text)})
        groups=[]
        for group in result['results']:
            cards=[]
            for doc in gold:
                hits=[(rank+1,h) for rank,h in enumerate(group['hits']) if h['doc_id']==doc['doc_id']]
                covered=0
                for span in doc['supporting_sentences']:
                    cursor=span['start']
                    for _,hit in sorted(hits,key=lambda pair:pair[1]['start']):
                        if hit['start']<=cursor:
                            cursor=max(cursor,hit['end'])
                    covered+=int(cursor>=span['end'])
                cards.append({**doc,'retrieved':bool(hits),'ranks':[rank for rank,_ in hits],
                              'covered_sentences':covered,'total_sentences':len(doc['supporting_sentences'])})
            found=sum(c['retrieved'] for c in cards)
            groups.append({'index_id':group['index_id'],'name':group['name'],'documents':cards,
                           'paragraph_recall':found/len(cards) if cards else 0,
                           'all_paragraphs':bool(cards) and found==len(cards),
                           'sentence_coverage':sum(c['covered_sentences'] for c in cards)/sum(c['total_sentences'] for c in cards) if cards else 0,
                           'corpus_matches':all(c['available'] for c in cards)})
        return {'matched':True,'case_id':row.get('id',row.get('_id')),'answer':row['answer'],
                'relations':row['evidences'],'groups':groups,
                'note':'标准关系和支持句来自 2Wiki，仅用于检索后的对照，不是模型预测。段落命中不等于支持句完整覆盖。'}

    def replay(self, data, store):
        k=int(data.get('k',10))
        if not 1<=k<=10:
            raise ValueError('已保存实验最多包含 Top-10，选择 1–10')
        question=next((q for q in (self.saved or {}).get('queries',[]) if q['id']==data.get('case_id')),None)
        if not question:
            raise ValueError('未找到已保存的实验样本')
        result={'question':question['question'],'mode':'saved','saved_at':self.saved['protocol']['created_utc'],
                'results':[{'index_id':g['index_id'],'name':g['name'],'hits':g['hits'][:k]} for g in question['results']]}
        result['evidence']=self.annotate(result,store)
        return result
