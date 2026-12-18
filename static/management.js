// Editing a model does not mutate existing index snapshots.
let editingModel = null;

function clearResults() {
    for (const id of ['results', 'ragResults', 'evidenceContent']) $(id).replaceChildren();
    $('evidenceMode').textContent = '语料、模型或索引已变更，请重新检索或载入实验。';
}

function renderManagement() {
    const selected = $('modelSelect').value;
    const types = {api:'接口模型', local:'本地语义模型', word:'分词哈希', char:'字符二元组哈希'};
    $('models').innerHTML = state.models.map(m => `
        <div class="item ${editingModel?.id === m.id ? 'editing' : ''}">
          <strong>${esc(m.name)}</strong> <span class="badge">${types[m.config.kind]}</span>
          <div class="muted">${esc(m.config.model || '256 维 · 固定哈希映射')}</div>
          <div class="row">
            <button class="secondary" data-model-edit="${m.id}">${m.config.model ? '修改配置' : '重命名'}</button>
            <button class="danger" data-delete="models/${m.id}">删除配置</button>
          </div>
        </div>`).join('');
    $('modelSelect').innerHTML = state.models.map(m =>
        `<option value="${m.id}">${esc(m.name)}</option>`).join('');
    if (state.models.some(m => m.id === selected)) $('modelSelect').value = selected;

    $('indexes').innerHTML = state.indexes.map(i => {
        const current = state.models.find(m => m.id === i.model_id);
        const next = current?.config || i.config;
        const hint = i.model_missing ? '模型已删除，重建将沿用索引快照。'
            : i.config_changed ? '配置已更新，重建后使用 ' + next.model + ' 的最新配置。' : '';
        return `<div class="item" id="index-${i.id}">
            <strong>${esc(i.name)}</strong>
            <span class="badge ${i.stale ? 'stale' : ''}">${i.stale ? '语料已过期' : '可检索'}</span>
            ${i.config_changed ? '<span class="badge stale">旧配置</span>' : ''}
            <div class="muted">${esc(i.config.model || types[i.config.kind])} · ${i.count} 块 · ${i.dimension} 维 · 分块 ${i.size} / 重叠 ${i.overlap}</div>
            <div class="muted">${esc(hint)}</div>
            ${next.kind === 'api' ? '<div class="muted">重建接口：' + esc(next.base_url) + '，可能产生费用。</div>' : ''}
            <div class="row">
              <button class="${i.stale || i.config_changed ? '' : 'secondary'}" data-rebuild="${i.id}">一键重建</button>
              <button class="danger" data-delete="indexes/${i.id}">删除索引</button>
            </div>
        </div>`;
    }).join('') || '<p class="muted">请分别选择两个模型，建立两个索引。</p>';

    // Preserve the user's comparison groups across save/rebuild and reordering.
    for (const [id, name] of [['indexChecks','index'], ['ragIndexChecks','ragIndex']]) {
        const previous = new Map([...$(id).querySelectorAll('input:not(:disabled)')].map(b => [b.value,b.checked]));
        $(id).innerHTML = state.indexes.map(i => {
            const attr = i.stale ? 'disabled' : previous.get(i.id) === false ? '' : 'checked';
            const status = i.stale ? '（已过期）' : i.config_changed ? '（旧配置）' : '';
            const url = i.config_changed && i.config.kind === 'api' ? ' · ' + esc(i.config.base_url) : '';
            return `<label class="check"><input type="checkbox" name="${name}" value="${i.id}" ${attr}>${esc(i.name)}${status}${url}</label>`;
        }).join('');
    }
}

function resetModel() {
    editingModel = null;
    $('modelForm').reset();
    $('apiKey').value = '';
    $('apiDetails').open = false;
    $('modelSummary').textContent = '添加真实嵌入接口';
    $('saveModel').textContent = '添加模型';
    $('modelHint').hidden = true;
    $('keyHint').textContent = '密钥仅保存在服务内存。建立索引会将正文发送到此地址。';
    $('apiKey').placeholder = '直接输入 API Key';
    $('apiFields').hidden = $('apiFields').disabled = false;
    $('localFields').hidden = $('localFields').disabled = true;
    $('encoderFields').hidden = $('encoderFields').disabled = false;
    $('models').querySelector('.editing')?.classList.remove('editing');
}

function showModel(model, edit) {
    resetModel();
    const c = model.config;
    const baseline = ['word','char'].includes(c.kind);
    $('encoderFields').hidden = $('encoderFields').disabled = baseline;
    $('apiFields').hidden = $('apiFields').disabled = c.kind !== 'api';
    $('localFields').hidden = $('localFields').disabled = c.kind !== 'local';
    $('modelName').value = model.name;
    $('modelId').value = c.model || '';
    $('apiBatch').value = c.batch_size || 10;
    $('queryPrefix').value = c.query_prefix || '';
    $('docPrefix').value = c.document_prefix || '';
    $('baseUrl').value = c.base_url || '';
    $('dimensions').value = c.dimensions || '';
    $('device').value = c.device || 'cpu';
    $('revision').value = c.revision || '';
    if (edit) {
        editingModel = model;
        $('modelSummary').textContent = '正在修改 · ' + model.name;
        $('saveModel').textContent = '保存修改';
        $('modelHint').hidden = false;
        $('modelHint').textContent = baseline ? '内置基线只可修改名称，哈希算法固定。'
            : '保存后，已有索引仍保留旧配置。请在 03 区重建需要更新的索引。';
        $('keyHint').textContent = '同一地址留空保留已有密钥。更换服务地址后请单独填写新密钥。';
        $('apiKey').placeholder = model.key_available ? '已有密钥，不回显' : '直接输入 API Key';
    }
    $('apiDetails').open = true;
    $('modelName').focus({preventScroll:true});
    $('apiDetails').scrollIntoView({block:'start'});
}

$('models').addEventListener('click', e => {
    const button = e.target.closest('[data-model-edit]');
    if (!button) return;
    showModel(state.models.find(m => m.id === button.dataset.modelEdit), true);
    button.closest('.item').classList.add('editing');
});
$('cancelModel').onclick = resetModel;
$('aliyunPreset').onclick = () => busy(async () => {
    showModel((await api('model-presets')).aliyun[0], false);
});
$('baseUrl').oninput = () => {
    $('apiKey').value = '';
    $('apiKey').placeholder = '请确认接口地址后再输入密钥';
};

$('modelForm').onsubmit = e => {
    e.preventDefault();
    busy(async () => {
        const id = editingModel?.id;
        const kind = editingModel?.config.kind || 'api';
        const config = {kind};
        if (kind === 'local' || kind === 'api') {
            Object.assign(config, {
                model:$('modelId').value, batch_size:Number($('apiBatch').value),
                query_prefix:$('queryPrefix').value, document_prefix:$('docPrefix').value
            });
        }
        if (kind === 'api') {
            Object.assign(config, {
                base_url:$('baseUrl').value, api_key:$('apiKey').value,
                dimensions:$('dimensions').value ? Number($('dimensions').value) : null
            });
        } else if (kind === 'local') {
            Object.assign(config, {device:$('device').value.trim(), revision:$('revision').value.trim()});
        }
        const result = await api(id ? 'models/' + id : 'models', id ? 'PUT' : 'POST',
            {name:$('modelName').value, config});
        resetModel();
        clearResults();
        await refresh();
        $('modelSelect').value = result.id;
        const pending = state.indexes.filter(i => i.model_id === result.id && i.config_changed).length;
        notice(pending ? `配置已保存。${pending} 个索引仍使用旧配置，可到 03 区一键重建。`
            : id ? '修改已保存' : '模型配置已添加，构建索引时验证接口');
    });
};

$('indexes').addEventListener('click', e => {
    const button = e.target.closest('[data-rebuild]');
    if (!button) return;
    const id = button.dataset.rebuild;
    const index = state.indexes.find(i => i.id === id);
    const config = state.models.find(m => m.id === index.model_id)?.config || index.config;
    if (config.kind === 'api' && !confirm(`将使用 ${config.model} 重建「${index.name}」。\n接口：${config.base_url}\n未缓存的正文将发送到该接口，可能产生费用。继续吗？`)) return;
    busy(async () => {
        button.textContent = '重建中…';
        notice('正在重建「' + index.name + '」，完成后将自动替换原索引。');
        try {
            await api('indexes/' + id + '/rebuild', 'POST', {});
        } finally {
            button.textContent = '一键重建';
        }
        clearResults();
        await refresh();
        notice('「' + index.name + '」已重建，可在 04 / 05 区使用。');
    });
});
