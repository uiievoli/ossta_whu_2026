"""Replay three-index rank fusion from compact, question-local IDs. Python 3.10+."""
import argparse
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MODELS = ('BGE', 'E5', 'v4')


def project(source):
    """Keep only ranking, chunk-to-paragraph mapping and labels. No text or credentials."""
    saved = json.loads(source.read_text(encoding='utf-8'))
    cases = []
    for q in saved['queries']:
        groups = q['results']
        names = [g['name'].lower() for g in groups]
        if len(groups) != 3 or not all(s in n for s, n in zip(('bge','e5','text-embedding-v4'), names)):
            raise ValueError('Expected BGE, E5 and text-embedding-v4 in that order')
        mapping = {}
        for group in groups:
            for hit in group['hits']:
                if mapping.setdefault(hit['chunk_id'], hit['doc_id']) != hit['doc_id']:
                    raise ValueError('Inconsistent paragraph ID')
        # IDs retain the original lexicographic tie-break order within each question.
        chunks = sorted(mapping)
        docs = sorted(set(mapping.values()) | set(q['gold_doc_ids']))
        cases.append(dict(id=q['id'], doc=[docs.index(mapping[c]) for c in chunks],
                          gold=sorted(docs.index(d) for d in q['gold_doc_ids']),
                          ranks=[[chunks.index(h['chunk_id']) for h in g['hits']] for g in groups]))
    return cases


def fuse(ranks, depth):
    """Rank only from positions, without access to answer or support labels."""
    scores = Counter()
    for order in ranks:
        for pos, chunk in enumerate(order[:depth], 1):
            scores[chunk] += 1 / (60 + pos)
    return sorted(scores, key=lambda c: (-scores[c], c))


def recall(case, order, k):
    found = {case['doc'][chunk] for chunk in order[:k]}
    return len(found.intersection(case['gold'])) / len(case['gold'])


def analyze(cases):
    with (HERE / 'metrics.csv').open(encoding='utf-8',newline='') as f:
        original = list(csv.DictReader(f))
    baseline = {(r['question_id'],r['model']):r for r in original}
    if len(cases) != 60 or len({c['id'] for c in cases}) != 60 or len(baseline) != 180:
        raise ValueError('Incomplete experiment')
    methods = (*MODELS, 'RRF10', 'RRF3')
    scores = {method:[] for method in methods}
    overlaps = {pair:[] for pair in combinations(range(3), 2)}
    union_hits = 0
    for number, case in enumerate(cases, 1):
        ranks = case['ranks']
        if len(ranks) != 3 or any(len(t) != 10 or len(set(t)) != 10 for t in ranks):
            raise ValueError('Expected three distinct Top-10 lists per question')
        for (a,b), values in overlaps.items():
            x,y = set(ranks[a]),set(ranks[b])
            values.append(len(x & y)/len(x | y))
        orders = ranks + [fuse(ranks,10), fuse(ranks,3)]
        union_hits += recall(case,orders[3],30) == 1
        for method, order in zip(methods,orders):
            if method in MODELS:
                ref = baseline[case['id'],method]
                for k in (5,10):
                    if recall(case,order,k) != float(ref['recall'+str(k)]):
                        raise ValueError('Mismatch with saved baseline')
            limit = 3 if method == 'RRF3' else 10
            scores[method].append([recall(case,order,k) for k in range(1,limit+1)])
        if number in (1,44,54):
            hits = [[i for i,c in enumerate(order,1) if case['doc'][c] in case['gold']] for order in orders[:4]]
            print('Case', number, 'support chunk ranks (BGE, E5, v4, RRF10):', hits)
    for method, rows in scores.items():
        print(method, 'all-support counts K=1..N:', [col.count(1) for col in zip(*rows)])
        print(method, 'mean recall:', [f'{mean(col):.2%}' for col in zip(*rows)])
    for (a,b),values in overlaps.items():
        print('Jaccard',MODELS[a],MODELS[b],f'{mean(values):.2%}')
    print('Union coverage:',union_hits,'of',len(cases))
    types = [baseline[c['id'],'BGE']['question_type'] for c in cases]
    print('Type, questions, Top-10 all-support counts (BGE, E5, v4, RRF10), union')
    for kind in sorted(set(types)):
        ids = [n for n,t in enumerate(types) if t == kind]
        complete = [sum(scores[m][i][9] == 1 for i in ids) for m in methods[:4]]
        covered = sum(recall(cases[i],fuse(cases[i]['ranks'],10),30) == 1 for i in ids)
        print(kind,len(ids),complete,covered)
    for k in (3,10):
        wins = {m:{i for i,row in enumerate(scores[m],1) if row[k-1]==1} for m in methods[:4]}
        print('K',k,'all three models:',len(set.intersection(*(wins[m] for m in MODELS))),
              'at least one:',len(set.union(*(wins[m] for m in MODELS))))
        print('RRF10 vs BGE gained',sorted(wins['RRF10']-wins['BGE']),
              'lost',sorted(wins['BGE']-wins['RRF10']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,help='Optionally verify against original retrieval results')
    args = parser.parse_args()
    cases = json.loads((HERE / 'lin_rankings.json').read_text(encoding='utf-8'))
    if args.source and project(args.source) != cases:
        parser.error('The supplied result file does not match the archived ranks')
    analyze(cases)
