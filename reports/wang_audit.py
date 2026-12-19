"""Check the saved 2Wiki indexes without calling the encoders or writing to the database."""
import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import chunks


def audit(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('BEGIN')
        docs = [dict(row) for row in db.execute('SELECT * FROM documents ORDER BY id')]
        signature = hashlib.sha256(json.dumps(docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        expected = {}
        single = 0
        for doc in docs:
            parts = chunks(doc['text'], 1000, 100)
            single += len(parts) == 1
            for start, end, text in parts:
                block = f"{doc['id']}:{start}:{end}:{text}".encode()
                expected[hashlib.sha256(block).hexdigest()] = (doc['id'],start,end,text)
        indexes = db.execute('SELECT * FROM indexes ORDER BY dimension').fetchall()
        if [i['dimension'] for i in indexes] != [384,768,1024]:
            raise ValueError('Expected the three original 2Wiki indexes')
        print('Documents:',len(docs),'Single chunk:',single,'Expected chunks per index:',len(expected))
        for index in indexes:
            name = json.loads(index['config'])['model']
            if index['signature'] != signature or (index['size'],index['overlap']) != (1000,100):
                raise ValueError(f'Corpus or chunk parameters changed for {name}')
            remaining = set(expected)
            size, error = 0, 0.0
            for row in db.execute('SELECT * FROM vectors WHERE index_id=?',(index['id'],)):
                ident = row['chunk_id']
                if ident not in remaining or expected[ident] != (row['doc_id'],row['start'],row['end'],row['text']):
                    raise ValueError(f'Unexpected or inconsistent chunk in {name}')
                remaining.remove(ident)
                vector = json.loads(row['vector'])
                if len(vector) != index['dimension'] or not all(math.isfinite(x) for x in vector):
                    raise ValueError(f'Invalid vector in {name}')
                error = max(error, abs(math.sqrt(sum(x*x for x in vector))-1))
                size += len(row['vector'].encode('utf-8'))
            if remaining or error > 1e-6:
                raise ValueError(f'Missing chunks or non-unit vectors in {name}')
            print(f'{name}: {len(expected)} chunks, {size} bytes ({size/2**20:.2f} MiB), max norm error {error:.3g}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('db',type=Path,nargs='?',default=Path('runs/2wiki-three/benchmark.db'))
    audit(parser.parse_args().db)
