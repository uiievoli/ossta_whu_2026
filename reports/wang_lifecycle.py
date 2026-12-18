"""Offline demonstration of model snapshots, transaction rollback and stale indexes."""
from pathlib import Path
import sqlite3
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Store


def simulate(config, texts, query=False):
    # Identical dimensions, orthogonal bases. Mixing A and B would change a hit's score.
    vector = [1.0, 0.0] if config['model'] == 'A' else [0.0, 1.0]
    return [vector for _ in texts]


def demo(store):
    doc = store.document({'title':'test', 'text':'index version one'})['id']
    model = store.model({'name':'simulation', 'config':{'kind':'local','model':'A'}})['id']
    indexes = [store.build({'model_id':model, 'name':n})['id'] for n in ('left','right')]

    def snapshot():
        with store.connect() as db:
            return tuple(db.execute('SELECT * FROM ' + table + ' ORDER BY rowid').fetchall()
                         for table in ('indexes','vectors'))

    def show(stage, expected):
        items = {i['id']:i for i in store.state()['indexes']}
        results = []
        for ident in indexes:
            item = items[ident]
            state = 'stale' if item['stale'] else 'old' if item['config_changed'] else 'current'
            try:
                result = store.compare({'index_ids':[ident], 'question':'test'})
            except ValueError as error:
                if not item['stale'] or '过期' not in str(error):
                    raise
                score = 'blocked'
            else:
                score = str(result['results'][0]['hits'][0]['score'])
            results.append((item['config']['model'], state, score))
        print(stage, *results)
        if results != expected:
            raise RuntimeError('Unexpected index state')

    a = ('A','current','1.0')
    old = ('A','old','1.0')
    b = ('B','current','1.0')
    show('1. Initial', [a,a])
    store.model({'name':'simulation','config':{'model':'B'}},model)
    show('2. Edited', [old,old])
    before = snapshot()
    with store.connect() as db:
        db.execute("CREATE TRIGGER interrupt_insert BEFORE INSERT ON vectors "
                   "BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END")
    try:
        store.rebuild(indexes[0])
    except sqlite3.IntegrityError as error:
        if str(error) != 'simulated write failure' or before != snapshot():
            raise
    else:
        raise RuntimeError('Expected a simulated write failure')
    show('3. Rolled back', [old,old])
    with store.connect() as db:
        db.execute('DROP TRIGGER interrupt_insert')
    store.rebuild(indexes[0])
    show('4. Rebuilt left', [b,old])
    store.document({'title':'test', 'text':'index version two'},doc)
    stale_a, stale_b = ('A','stale','blocked'), ('B','stale','blocked')
    show('5. Changed document', [stale_b,stale_a])
    store.rebuild(indexes[0])
    show('6. Rebuilt left', [b,stale_a])


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder, patch('app.embed', side_effect=simulate):
        demo(Store(Path(folder)/'temporary.db'))
