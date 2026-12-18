"""Combine disjoint model runs only when their evaluation protocols match."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sqlite3
from benchmark_2wiki import render_report


def combine(left,right):
    keys=('dataset','split','pool_examples','paragraphs','eval_questions','seed',
          'chunk_size','overlap','chunks_per_index','source_sha256')
    if any(left['protocol'][k]!=right['protocol'][k] for k in keys):
        raise ValueError('Cannot merge different evaluation protocols')
    output=copy.deepcopy(left)
    right_queries={q['id']:q for q in right['queries']}
    if len(right_queries)!=len(left['queries']):
        raise ValueError('Query sets differ')
    for query in output['queries']:
        other=right_queries[query['id']]
        if any(query[k]!=other[k] for k in ('question','gold_doc_ids','answer')):
            raise ValueError('Query or ground truth differs')
        query['results']+=other['results']
    output['metrics']+=right['metrics']
    output['protocol']['model_configs']+=right['protocol']['model_configs']
    output['protocol']['run_note']='Models evaluated in separate sequential runs with identical corpus and questions; latency is not a simultaneous hardware comparison.'
    output['protocol']['component_times_utc']=[left['protocol']['created_utc'],right['protocol']['created_utc']]
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left',type=Path)
    parser.add_argument('right',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Output must be a new directory')
    result=combine(json.loads((args.left/'results.json').read_text(encoding='utf-8')),
                   json.loads((args.right/'results.json').read_text(encoding='utf-8')))
    args.output.mkdir(parents=True)
    # Database backup creates a consistent independent copy, leaving originals untouched.
    with sqlite3.connect(args.left/'benchmark.db') as src,sqlite3.connect(args.output/'benchmark.db') as dst:
        src.backup(dst)
    with sqlite3.connect(args.output/'benchmark.db') as db:
        db.execute('ATTACH DATABASE ? AS other',(str((args.right/'benchmark.db').resolve()),))
        for table in ('models','indexes','vectors'):
            db.execute(f'INSERT INTO main.{table} SELECT * FROM other.{table}')
    shutil.copyfile(args.left/'source_rows.json',args.output/'source_rows.json')
    (args.output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    render_report(result,args.output/'report.html')
    print(json.dumps(result['metrics'],ensure_ascii=True,indent=2))


if __name__=='__main__':
    main()
