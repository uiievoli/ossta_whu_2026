"""OSSTA retrieval lab: small, dependency-free local development server."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import time
import urllib.request
import urllib.error
from http.client import HTTPException
from urllib.parse import urlparse
import uuid
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent


def uid():
    return uuid.uuid4().hex


def clean_api_key(value):
    key=str(value).strip()
    if not key or len(key)>4096 or '\n' in key or '\r' in key:
        raise ValueError('请输入有效的 API Key')
    return key


def normalize(vector):
    vector = [float(x) for x in vector]
    if not vector or not all(math.isfinite(x) for x in vector):
        raise ValueError('模型返回空向量或非有限数值')
    norm = math.sqrt(sum(x*x for x in vector))
    return [x/norm for x in vector] if norm else vector


def embed(config, texts, query=False):
    prefix = config.get('query_prefix' if query else 'document_prefix', '')
    texts = [prefix + text for text in texts]
    if config['kind'] == 'local':
        from local_embeddings import encode_local
        return [normalize(v) for v in encode_local(config,texts)]
    if config['kind'] in ('char', 'word'):
        result = []
        for text in texts:
            tokens = re.findall(r'[a-z0-9]+|[\u4e00-\u9fff]', text.lower())
            if config['kind'] == 'char':
                compact = ''.join(tokens)
                tokens = [compact[i:i+2] for i in range(max(1, len(compact)-1))]
            vector = [0.0]*256
            for token in tokens:
                digest = hashlib.sha256(token.encode()).digest()
                vector[int.from_bytes(digest[:4], 'big') % 256] += 1 if digest[4] % 2 else -1
            result.append(normalize(vector))
        return result
    if config['kind'] != 'api':
        raise ValueError('未知模型类型')
    key_name = config.get('key_env', '')
    key = config.get('api_key','') or (os.environ.get(key_name, '') if key_name else '')
    if key_name and not key:
        raise ValueError('尚未设置 API Key。建库或重建请在 02 区设置模型密钥，检索可在 04 区输入。')
    result = []
    batch_size = int(config.get('batch_size',10))
    if not 1 <= batch_size <= 32:
        raise ValueError('API batch_size 应为 1–32')
    for offset in range(0, len(texts), batch_size):
        payload = {'model': config['model'], 'input': texts[offset:offset+batch_size], 'encoding_format': 'float'}
        if config.get('dimensions'):
            payload['dimensions'] = int(config['dimensions'])
        cache_key = hashlib.sha256(json.dumps([config['base_url'],payload],sort_keys=True).encode()).hexdigest()
        cache_file = ROOT/'data'/'embedding-cache'/(cache_key+'.json')
        if not query and cache_file.exists():
            cached=json.loads(cache_file.read_text(encoding='utf-8'))
            result.extend(cached)
            continue
        headers = {'Content-Type': 'application/json'}
        if key:
            headers['Authorization'] = 'Bearer ' + key
        req = urllib.request.Request(config['base_url'].rstrip('/')+'/embeddings',
                                     json.dumps(payload).encode(), headers)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=90) as response:
                    data = json.load(response)['data']
                break
            except urllib.error.HTTPError as exc:
                status=exc.code
                exc.close()
                if status in (429,500,502,503,504) and attempt<3:
                    time.sleep(2**attempt)
                    continue
                raise ValueError(f'嵌入接口 HTTP {status}，请检查模型配置') from None
            except (urllib.error.URLError, TimeoutError, HTTPException, ConnectionError):
                if attempt<3:
                    time.sleep(2**attempt)
                    continue
                raise ValueError('无法连接嵌入接口或请求超时') from None
        expected = len(texts[offset:offset+batch_size])
        if sorted(row['index'] for row in data) != list(range(expected)):
            raise ValueError('嵌入接口返回数量或索引错误')
        batch_vectors=[normalize(row['embedding']) for row in sorted(data, key=lambda x: x['index'])]
        if not query:
            cache_file.parent.mkdir(parents=True,exist_ok=True)
            temporary=cache_file.with_suffix('.'+uid()+'.tmp')
            temporary.write_text(json.dumps(batch_vectors),encoding='utf-8')
            temporary.replace(cache_file)
            if offset%100==0:
                print(f'API document embeddings: {min(offset+batch_size,len(texts))}/{len(texts)}',flush=True)
        result.extend(batch_vectors)
    if len({len(v) for v in result}) != 1:
        raise ValueError('模型返回向量维度不一致')
    return result


def chunks(text, size, overlap):
    if not 32 <= size <= 4000 or not 0 <= overlap < size:
        raise ValueError('分块长度须为 32–4000 字符，重叠须小于长度')
    result = []
    start = 0
    while start < len(text):
        end = min(start+size, len(text))
        if text[start:end].strip():
            result.append((start, end, text[start:end]))
        if end == len(text):
            break
        start = end-overlap
    return result


class Store:
    def __init__(self, path):
        self.path = path
        self.api_keys = {}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,title TEXT,source TEXT,text TEXT);
                CREATE TABLE IF NOT EXISTS models(id TEXT PRIMARY KEY,name TEXT,config TEXT);
                CREATE TABLE IF NOT EXISTS indexes(id TEXT PRIMARY KEY,name TEXT,model_id TEXT,config TEXT,signature TEXT,size INTEGER,overlap INTEGER,dimension INTEGER,created REAL);
                CREATE TABLE IF NOT EXISTS vectors(index_id TEXT REFERENCES indexes(id) ON DELETE CASCADE,chunk_id TEXT,doc_id TEXT,title TEXT,start INTEGER,end INTEGER,text TEXT,vector TEXT,PRIMARY KEY(index_id,chunk_id));
            ''')
            if not db.execute('SELECT 1 FROM models LIMIT 1').fetchone():
                for kind, name in [('word', '离线基线 · 分词哈希'), ('char', '离线基线 · 字符二元组哈希')]:
                    db.execute('INSERT INTO models VALUES(?,?,?)', (uid(), name, json.dumps({'kind':kind})))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def signature(self, docs):
        return hashlib.sha256(json.dumps([dict(d) for d in docs], sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def state(self):
        with self.connect() as db:
            db.execute('BEGIN')
            docs = db.execute('SELECT * FROM documents ORDER BY id').fetchall()
            signature = self.signature(docs)
            indexes = []
            for row in db.execute('SELECT * FROM indexes ORDER BY created DESC'):
                item = dict(row)
                item['config'] = json.loads(item['config'])
                item['stale'] = item['signature'] != signature
                item['count'] = db.execute('SELECT count(*) FROM vectors WHERE index_id=?', (item['id'],)).fetchone()[0]
                indexes.append(item)
            models = [dict(r) for r in db.execute('SELECT * FROM models')]
            configs = {}
            for model in models:
                model['config'] = json.loads(model['config'])
                config = configs[model['id']] = model['config']
                model['key_available'] = bool(self.api_keys.get(self.key_slot(model['id'], config))
                                              or os.environ.get(config.get('key_env','')))
            for item in indexes:
                current = configs.get(item['model_id'])
                item['model_missing'] = current is None
                item['config_changed'] = current is not None and current != item['config']
            return {'documents':[dict(d) for d in docs], 'models':models, 'indexes':indexes}

    def document(self, data, ident=None):
        title, text = str(data.get('title', '')).strip(), str(data.get('text', '')).strip()
        if not title or not text:
            raise ValueError('标题与正文不能为空')
        with self.connect() as db:
            if ident:
                if not db.execute('SELECT 1 FROM documents WHERE id=?', (ident,)).fetchone():
                    raise ValueError('文档不存在')
                db.execute('UPDATE documents SET title=?,source=?,text=? WHERE id=?', (title, str(data.get('source','')), text, ident))
            else:
                ident = uid()
                db.execute('INSERT INTO documents VALUES(?,?,?,?)', (ident,title,str(data.get('source','')),text))
        return {'id':ident}

    @staticmethod
    def key_slot(model_id, config):
        # Old indexes can still query their original endpoint after a model edit.
        return model_id, config.get('base_url', '').rstrip('/')

    def model(self, data, ident=None):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            previous = None
            if ident is not None:
                row = db.execute('SELECT * FROM models WHERE id=?', (ident,)).fetchone()
                if not row:
                    raise ValueError('模型配置不存在')
                previous = json.loads(row['config'])
            name = str(data.get('name', '')).strip()
            if not name:
                raise ValueError('配置名称不能为空')
            config = {**(previous or {}), **data['config']}
            if previous and config['kind'] != previous['kind']:
                raise ValueError('不能修改已有模型的类型')
            api_key = clean_api_key(config['api_key']) if config.get('api_key') else ''
            if previous and previous['kind'] in ('word','char'):
                # The built-in encoders have fixed parameters. Only their names are editable.
                config = previous
            else:
                config = self.validate_config(config)
            if previous:
                # Never forward an existing environment credential to a new endpoint.
                if config['kind'] == 'api':
                    same_url = self.key_slot(ident, previous) == self.key_slot(ident, config)
                    config['key_env'] = previous.get('key_env','') if same_url else ''
                db.execute('UPDATE models SET name=?,config=? WHERE id=?', (name,json.dumps(config),ident))
            else:
                ident = uid()
                db.execute('INSERT INTO models VALUES(?,?,?)', (ident,name,json.dumps(config)))
        if api_key and config['kind'] == 'api':
            self.api_keys[self.key_slot(ident, config)] = api_key
        return {'id':ident}

    @staticmethod
    def validate_config(raw):
        allowed = ('kind','base_url','model','key_env','query_prefix','document_prefix','revision','device')
        config = {k:str(raw.get(k,'')) for k in allowed}
        kind = config.get('kind')
        if kind not in ('local','api'):
            raise ValueError('请选择 local 或 api 类型')
        config['model'] = config['model'].strip()
        if not config['model']:
            raise ValueError('模型 ID 不能为空')
        if kind == 'api':
            config['base_url'] = config['base_url'].strip()
            url = urlparse(config['base_url'])
            if url.scheme not in ('http','https') or not url.hostname or url.username is not None or url.query or url.fragment:
                raise ValueError('请填写不含凭据和查询参数的 HTTP(S) 接口地址，结尾通常为 /v1')
        config['batch_size'] = int(raw.get('batch_size',16 if kind=='local' else 10))
        if not 1<=config['batch_size']<=32:
            raise ValueError('batch_size 须为 1–32')
        if kind == 'local':
            config['device'] = config['device'] or 'cpu'
        if kind == 'api' and raw.get('dimensions') not in (None, ''):
            config['dimensions'] = int(raw['dimensions'])
            if config['dimensions']<=0:
                raise ValueError('dimensions 须为正数')
        return config

    def credentials(self,data):
        ident=str(data.get('model_id',''))
        key=clean_api_key(data.get('api_key',''))
        if 'index_ids' in data:
            ids=list(dict.fromkeys(data['index_ids']))
            if not 1<=len(ids)<=4:
                raise ValueError('请选择 1–4 个索引')
            targets=[]
            with self.connect() as db:
                for index_id in ids:
                    row=db.execute('SELECT model_id,config FROM indexes WHERE id=?',(index_id,)).fetchone()
                    if not row:
                        raise ValueError('索引不存在')
                    config = json.loads(row['config'])
                    if config['kind']=='api':
                        targets.append(self.key_slot(row['model_id'],config))
            if not targets:
                raise ValueError('所选索引均为本地模型，不需要 API Key')
            if len({url for _, url in targets}) > 1:
                raise ValueError('勾选的接口地址不同，请按地址分别设置 API Key')
            for target in targets:
                self.api_keys[target]=key
            return {'ok':True}
        if ident != '__generation__':
            with self.connect() as db:
                model=db.execute('SELECT config FROM models WHERE id=?',(ident,)).fetchone()
            if not model or json.loads(model['config'])['kind']!='api':
                raise ValueError('请选择有效的 API 模型')
            ident = self.key_slot(ident, json.loads(model['config']))
        self.api_keys[ident]=key
        return {'ok':True}

    def rebuild(self, ident):
        return self.build({}, rebuild_id=ident)

    def build(self, data, rebuild_id=None):
        # Capture the inputs together, then release the DB while encoding.
        with self.connect() as db:
            db.execute('BEGIN')
            old = None
            if rebuild_id is not None:
                old = db.execute('SELECT * FROM indexes WHERE id=?', (rebuild_id,)).fetchone()
                if not old:
                    raise ValueError('索引不存在')
                data = dict(old)
            model_id = data['model_id']
            docs = db.execute('SELECT * FROM documents ORDER BY id').fetchall()
            model = db.execute('SELECT * FROM models WHERE id=?', (model_id,)).fetchone()
        if not docs or (not model and not old):
            raise ValueError('请先添加文档并选择有效模型')
        size, overlap = int(data.get('size',400)), int(data.get('overlap',60))
        config = json.loads((model or old)['config'])
        signature = self.signature(docs)
        records = []
        for doc in docs:
            for start, end, text in chunks(doc['text'],size,overlap):
                chunk_id = hashlib.sha256(f"{doc['id']}:{start}:{end}:{text}".encode()).hexdigest()
                records.append((chunk_id,doc['id'],doc['title'],start,end,text))
        key = self.api_keys.get(self.key_slot(model_id, config), '')
        vectors = embed({**config,'api_key':key},[r[-1] for r in records])
        if not vectors or len(vectors) != len(records) or not vectors[0] or any(len(v) != len(vectors[0]) for v in vectors):
            raise ValueError('嵌入结果数量或维度异常，请检查模型配置')
        dimension = len(vectors[0])
        if config.get('dimensions') and dimension != config['dimensions']:
            raise ValueError('实际向量维度与配置不符，请检查模型配置')
        ident = rebuild_id or uid()
        # Replace only after rechecking every input under the SQLite write lock.
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            current = db.execute('SELECT * FROM documents ORDER BY id').fetchall()
            if self.signature(current) != signature:
                raise ValueError('构建期间文档发生变化，请重新构建')
            if db.execute('SELECT * FROM models WHERE id=?',(model_id,)).fetchone() != model:
                raise ValueError('构建期间模型配置已变化，请重新构建')
            if old:
                if db.execute('SELECT * FROM indexes WHERE id=?',(ident,)).fetchone() != old:
                    raise ValueError('构建期间索引已删除或已被重建，请刷新页面')
                db.execute('UPDATE indexes SET config=?,signature=?,dimension=?,created=? WHERE id=?',
                           (json.dumps(config),signature,dimension,time.time(),ident))
                db.execute('DELETE FROM vectors WHERE index_id=?',(ident,))
            else:
                db.execute('INSERT INTO indexes VALUES(?,?,?,?,?,?,?,?,?)',
                           (ident,str(data.get('name') or model['name']),model_id,json.dumps(config),signature,size,overlap,dimension,time.time()))
            db.executemany('INSERT INTO vectors VALUES(?,?,?,?,?,?,?,?)',
                           [(ident,*r,json.dumps(v)) for r,v in zip(records,vectors)])
        return {'id':ident}

    def compare(self, data):
        question = str(data.get('question','')).strip()
        ids = list(dict.fromkeys(data.get('index_ids',[])))
        k = int(data.get('k',5))
        if not question or not 1 <= k <= 50 or not 1 <= len(ids) <= 4:
            raise ValueError('请输入问题，选择 1–4 个索引，Top-K 为 1–50')
        results, signatures = [], set()
        with self.connect() as db:
            signature = self.signature(db.execute('SELECT * FROM documents ORDER BY id').fetchall())
            for ident in ids:
                index = db.execute('SELECT * FROM indexes WHERE id=?',(ident,)).fetchone()
                if not index or index['signature'] != signature:
                    raise ValueError('索引不存在或已过期，请重新建立')
                signatures.add((index['signature'],index['size'],index['overlap']))
                config=json.loads(index['config'])
                key = self.api_keys.get(self.key_slot(index['model_id'],config),'')
                if config['kind']=='api' and config.get('key_env') and not (key or os.environ.get(config['key_env'])):
                    raise ValueError('索引「'+index['name']+'」尚未设置 API Key。请在“04 / 同问题检索对比”的 API Key 输入框中填写密钥后重试。')
                start = time.perf_counter()
                query = embed({**config,'api_key':key},[question],query=True)[0]
                if len(query) != index['dimension']:
                    raise ValueError('查询向量维度发生变化，请检查模型版本并重建索引')
                # Read metadata and vectors from one snapshot, without locking during API requests.
                db.execute('BEGIN')
                current_index = db.execute('SELECT * FROM indexes WHERE id=?',(ident,)).fetchone()
                current_docs = db.execute('SELECT * FROM documents ORDER BY id').fetchall()
                if current_index != index or self.signature(current_docs) != signature:
                    raise ValueError('检索期间索引或文档有变更，请重新检索')
                hits = []
                for row in db.execute('SELECT * FROM vectors WHERE index_id=?',(ident,)):
                    vector = json.loads(row['vector'])
                    hit = dict(row)
                    del hit['vector']
                    hit['score'] = sum(a*b for a,b in zip(query,vector))
                    hits.append(hit)
                db.commit()
                hits.sort(key=lambda h:(-h['score'],h['chunk_id']))
                results.append({'index_id':ident,'name':index['name'],'kind':json.loads(index['config'])['kind'],
                                'elapsed_ms':round((time.perf_counter()-start)*1000,2),'hits':hits[:k]})
        overlap = None
        if len(results) == 2:
            a,b = [set(h['chunk_id'] for h in r['hits']) for r in results]
            overlap = len(a & b)/len(a | b) if a | b else 1
        return {'question':question,'comparable':len(signatures)==1,'topk_jaccard':overlap,'results':results}

    def delete(self, kind, ident):
        table = {'documents':'documents','models':'models','indexes':'indexes'}.get(kind)
        if not table:
            raise ValueError('未知资源')
        with self.connect() as db:
            if table == 'documents':
                db.execute('DELETE FROM vectors WHERE doc_id=?',(ident,))
            db.execute(f'DELETE FROM {table} WHERE id=?',(ident,))
        return {'ok':True}


class Handler(BaseHTTPRequestHandler):
    store = None
    generation_config = None
    evidence_view = None

    def compare(self,data):
        result=self.store.compare(data)
        if self.evidence_view:
            result['evidence']=self.evidence_view.annotate(result,self.store)
            result['mode']='live'
        return result

    def replay(self,data):
        if not self.evidence_view:
            raise ValueError('未配置证据可视化数据')
        return self.evidence_view.replay(data,self.store)

    def rag(self,data):
        from rag import generate
        if not self.generation_config:
            raise ValueError('服务未配置生成模型')
        result=self.store.compare(data)
        for group in result['results']:
            group['generation']=generate(result['question'],group['hits'],{**self.generation_config,'api_key':self.store.api_keys.get('__generation__','')})
        if self.evidence_view:
            result['evidence']=self.evidence_view.annotate(result,self.store)
            result['mode']='live'
        return result

    def reply(self, status, data):
        body = json.dumps(data,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ('/static/evidence.js','/static/management.js'):
            body=(ROOT/self.path[1:]).read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/javascript; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == '/api/evidence-cases':
            self.reply(200,{'cases':self.evidence_view.cases() if self.evidence_view else []})
        elif self.path == '/api/state':
            self.reply(200,self.store.state())
        elif self.path == '/api/model-presets':
            self.reply(200,{'local':json.loads((ROOT/'models.local.json').read_text(encoding='utf-8')),
                            'aliyun':json.loads((ROOT/'models.aliyun.example.json').read_text(encoding='utf-8'))})
        elif self.path == '/api/generation':
            config=self.generation_config or {}
            self.reply(200,{'model':config.get('model'),'configured':bool(config),
                           'key_available':bool(self.store.api_keys.get('__generation__') or os.environ.get(config.get('key_env','DASHSCOPE_API_KEY')))})
        elif self.path in ('/','/index.html'):
            body = (ROOT/'static'/'index.html').read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.reply(404,{'error':'页面不存在'})

    def mutate(self):
        # Local application: block cross-origin browser writes, including DNS rebinding.
        if self.headers.get('Host') not in (f'127.0.0.1:{self.server.server_port}',f'localhost:{self.server.server_port}'):
            self.reply(403,{'error':'不允许的主机'})
            return
        origin = self.headers.get('Origin')
        if origin and origin != 'http://'+self.headers['Host']:
            self.reply(403,{'error':'不允许跨源请求'})
            return
        try:
            length = int(self.headers.get('Content-Length',0))
            if not 0 <= length <= 5_000_000:
                raise ValueError('请求不能超过 5MB')
            data = json.loads(self.rfile.read(length)) if length else {}
            if self.command == 'DELETE':
                _,api,kind,ident = self.path.split('/')
                result = self.store.delete(kind,ident)
            elif self.command == 'PUT' and self.path.startswith('/api/documents/'):
                result = self.store.document(data,self.path.rsplit('/',1)[1])
            elif self.command == 'PUT' and re.fullmatch(r'/api/models/[^/]+',self.path):
                result = self.store.model(data,self.path.rsplit('/',1)[1])
            elif self.command == 'POST' and re.fullmatch(r'/api/indexes/[^/]+/rebuild',self.path):
                result = self.store.rebuild(self.path.split('/')[3])
            else:
                actions = {'/api/documents':self.store.document,'/api/models':self.store.model,
                           '/api/indexes':self.store.build,'/api/compare':self.compare,'/api/rag':self.rag,'/api/credentials':self.store.credentials,'/api/evidence/replay':self.replay}
                if self.path not in actions:
                    self.reply(404,{'error':'接口不存在'})
                    return
                result = actions[self.path](data)
            self.reply(200,result)
        except (ValueError,KeyError,TypeError,OverflowError) as exc:
            self.reply(400,{'error':str(exc)})
        except Exception:
            self.reply(500,{'error':'服务内部错误，请检查服务端日志'})
            import traceback
            traceback.print_exc()

    do_POST = mutate
    do_PUT = mutate
    do_DELETE = mutate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--db',default=str(ROOT/'data'/'ossta.db'))
    parser.add_argument('--models',help='导入模型 JSON 配置（同名同配置不会重复导入）')
    parser.add_argument('--generation-config',default=str(ROOT/('generation.json' if (ROOT/'generation.json').exists() else 'generation.example.json')))
    args = parser.parse_args()
    Handler.store = Store(args.db)
    from evidence import EvidenceView
    Handler.evidence_view=EvidenceView(ROOT/'runs'/'2wiki-smoke'/'source_rows.json',ROOT/'runs'/'2wiki-three'/'results.json')
    Handler.generation_config=json.loads(Path(args.generation_config).read_text(encoding='utf-8'))
    if args.models:
        for model in json.loads(Path(args.models).read_text(encoding='utf-8')):
            existing = Handler.store.state()['models']
            if not any(m['name']==model['name'] for m in existing):
                Handler.store.model(model)
    server = ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'OSSTA: http://127.0.0.1:{args.port}',flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == '__main__':
    main()
