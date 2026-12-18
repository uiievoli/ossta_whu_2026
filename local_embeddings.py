"""Lazy, cached SentenceTransformers inference; optional dependencies only."""
from pathlib import Path
import threading

_models = {}
_lock = threading.RLock()


def encode_local(config, texts):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ValueError('本地模型需要依赖：python -m pip install -r requirements-local.txt') from None
    name = config['model']
    device = config.get('device','cpu')
    revision = config.get('revision') or None
    key = (name,device,revision)
    # Serialize model creation and inference to bound CPU/GPU memory usage.
    with _lock:
        if key not in _models:
            _models[key] = SentenceTransformer(name,device=device,revision=revision,
                cache_folder=str(Path(__file__).parent/'data'/'models'),trust_remote_code=False)
        model = _models[key]
        lengths = model.tokenizer(texts, truncation=False, add_special_tokens=True)['input_ids']
        if any(len(ids)>model.max_seq_length for ids in lengths):
            raise ValueError(f'输入超过本地模型 {model.max_seq_length} token 上限，请缩短分块（已禁止静默截断）')
        return model.encode(texts,batch_size=int(config.get('batch_size',16)),
                            normalize_embeddings=True,show_progress_bar=False).tolist()
