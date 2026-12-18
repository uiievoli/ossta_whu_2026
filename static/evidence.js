/* Evaluation-only evidence view; never changes retrieval or generation inputs. */
let evidenceResult=null, evidenceModel=0;
const evidenceColors={hit:'#13835e',partial:'#a66a12',miss:'#bf3545',other:'#64748b'};
function relationSvg(relations){
  const names=[...new Set(relations.flatMap(r=>[r[0],r[2]]))];
  const positions=names.map((_,i)=>({x:155+(i%3)*320,y:60+Math.floor(i/3)*140}));
  const edges=relations.map(([s,p,o])=>{const a=positions[names.indexOf(s)],b=positions[names.indexOf(o)];
    const forward=b.x>a.x,vertical=b.x===a.x;
    const x1=vertical?a.x:a.x+(forward?116:-116),x2=vertical?b.x:b.x+(forward?-116:116);
    const y1=vertical?a.y+28:a.y,y2=vertical?b.y-28:b.y;
    return `<path d="M${x1},${y1} L${x2},${y2}" stroke="#7188b0" stroke-width="2" marker-end="url(#relationArrow)"/><text x="${(x1+x2)/2}" y="${(y1+y2)/2-12}" text-anchor="middle" font-size="12" fill="#435779">${esc(p)}</text>`}).join('');
  const nodes=names.map((n,i)=>{const p=positions[i];return `<g><title>${esc(n)}</title><rect x="${p.x-116}" y="${p.y-27}" width="232" height="54" rx="12" fill="#eaf1ff" stroke="#b5c9ee"/><text x="${p.x}" y="${p.y+5}" text-anchor="middle" font-size="13" fill="#24436d">${esc(n.length>28?n.slice(0,26)+'…':n)}</text></g>`}).join('');
  return `<svg viewBox="0 0 960 ${Math.max(130,Math.ceil(names.length/3)*140)}" role="img" aria-label="数据集标注的实体关系图"><defs><marker id="relationArrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10z" fill="#7188b0"/></marker></defs>${edges}${nodes}</svg>`;
}
function renderEvidence(result){
  evidenceResult=result;evidenceModel=0;
  const e=result.evidence;
  $('evidenceContent').innerHTML='';
  if(!e?.matched){$('evidenceMode').textContent=e?.message||'当前结果没有可用的标准标注。';return}
  $('evidenceMode').textContent=result.mode==='saved'?`已保存实验 · 非实时调用 · ${result.saved_at||''}`:'本次实时检索 · 检索完成后的标准证据对照';
  $('evidenceContent').innerHTML=`<p class="evidence-question">${esc(result.question)}</p><p class="muted">样本 ${esc(e.case_id)} · ${esc(e.note)}</p><h3>标准实体关系</h3><div class="relation-canvas">${relationSvg(e.relations)}</div><details><summary>查看完整关系与标准答案</summary>${e.relations.map(([s,p,o])=>`<p>${esc(s)} → ${esc(p)} → ${esc(o)}</p>`).join('')}<p>标准答案：${esc(e.answer)}</p></details><h3>模型证据覆盖对比</h3><div class="evidence-table-wrap"><table class="evidence-table"><thead><tr><th>检索模型</th><th>支持段落召回</th><th>找齐全部段落</th><th>支持句覆盖</th></tr></thead><tbody>${e.groups.map(g=>`<tr><td>${esc(g.name)}</td><td>${(g.paragraph_recall*100).toFixed(1)}%</td><td>${g.all_paragraphs?'是':'否'}</td><td>${(g.sentence_coverage*100).toFixed(1)}%</td></tr>`).join('')}</tbody></table></div><p class="muted">支持句覆盖按命中块的字符范围计算；同一段落的重复块不重复计分。若当前语料已改动，下方会显示警告。单题结果不代表模型总体排名。</p><label for="evidenceModel">查看某个模型的证据节点</label><select id="evidenceModel">${e.groups.map((g,i)=>`<option value="${i}">${esc(g.name)}</option>`).join('')}</select><p class="evidence-legend"><span style="color:#13835e">● 支持句全部覆盖</span> <span style="color:#a66a12">● 命中段落但支持句不全</span> <span style="color:#bf3545">● 标准证据遗漏</span> <span style="color:#64748b">● 其他检索段落</span></p><div id="evidenceNodes" class="evidence-nodes"></div><div id="evidenceInspector" class="evidence-inspector" tabindex="-1"><p class="muted">点击上方节点查看原文。黄色高亮来自数据集支持句标注。</p></div>`;
  $('evidenceModel').onchange=()=>{evidenceModel=Number($('evidenceModel').value);renderEvidenceNodes()};
  renderEvidenceNodes();
}
window.renderEvidence=renderEvidence;
function renderEvidenceNodes(){
  const group=evidenceResult.evidence.groups[evidenceModel],hits=evidenceResult.results[evidenceModel].hits;
  const goldIds=new Set(group.documents.map(d=>d.doc_id));
  const others=[...new Set(hits.filter(h=>!goldIds.has(h.doc_id)).map(h=>h.doc_id))].map(id=>hits.find(h=>h.doc_id===id));
  $('evidenceMode').textContent=evidenceResult.mode==='saved'?`已保存实验 · 非实时调用 · ${evidenceResult.saved_at||''}`:'本次实时检索 · 检索完成后的标准证据对照';if(!group.corpus_matches)$('evidenceMode').textContent+=' · 注意：部分标准段落不在当前语料中或已改动，当前展示为历史标注对照';
  $('evidenceNodes').innerHTML=group.documents.map((d,i)=>{const status=!d.retrieved?'miss':d.covered_sentences===d.total_sentences?'hit':'partial';
    return `<button type="button" class="evidence-node ${status}" data-gold="${i}"><strong>${esc(d.title)}</strong><span>${!d.retrieved?'未召回':`命中排名 #${d.ranks.join('、#')}`}</span><small>支持句 ${d.covered_sentences}/${d.total_sentences}${d.available?'':' · 当前语料缺失或改动'}</small></button>`}).join('')+others.map((h,i)=>`<button type="button" class="evidence-node other" data-other="${i}"><strong>${esc(h.title)}</strong><span>其他检索段落 · #${hits.indexOf(h)+1}</span><small>不是本题标注的支持段落</small></button>`).join('');
  $('evidenceInspector').innerHTML='<p class="muted">点击节点查看原文及命中块范围。</p>';
  $('evidenceNodes').onclick=event=>{
    const button=event.target.closest('[data-gold],[data-other]');if(!button)return;
    const gold=button.hasAttribute('data-gold'),doc=gold?group.documents[Number(button.dataset.gold)]:others[Number(button.dataset.other)];
    const matches=hits.map((h,i)=>({h,rank:i+1})).filter(x=>x.h.doc_id===doc.doc_id);
    const body=gold?doc.segments.map(s=>s.support?`<mark>${esc(s.text)}</mark>`:esc(s.text)).join(''):esc(doc.text);
    $('evidenceInspector').innerHTML=`<h3>${esc(doc.title)}</h3><p class="muted">${gold?'标准支持段落 · 黄色为支持句':'检索命中文本块 · 非标准支持段落'}${gold&&!doc.available?' · 原始标注正文与当前语料不一致':''}</p><div class="evidence-original">${body}</div><h4>本模型命中的文本块</h4>${matches.length?matches.map(({h,rank})=>`<details><summary>#${rank} · 字符 [${h.start}, ${h.end}) · cosine ${h.score.toFixed(4)}</summary><p class="evidence-original">${esc(h.text)}</p></details>`).join(''):'<p>没有命中该段落。</p>'}`;
    document.querySelectorAll('.evidence-node').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
  };
}
async function loadEvidenceReplay(){
  await busy(async()=>{notice('正在载入已保存实验，无需 API 调用…');const result=await api('evidence/replay','POST',{case_id:$('evidenceCase').value,k:Number($('evidenceK').value)});renderEvidence(result);$('question').value=result.question;$('ragQuestion').value=result.question;notice('已载入历史证据对照；运行 04 或 05 可更新为实时结果。')});
}
$('loadEvidence').onclick=loadEvidenceReplay;
(async()=>{try{const data=await api('evidence-cases');$('evidenceCase').innerHTML=data.cases.map(c=>`<option value="${esc(c.id)}">${esc(c.question)}</option>`).join('');if(data.cases.some(c=>c.id==='b411910a0bdd11eba7f7acde48001122'))$('evidenceCase').value='b411910a0bdd11eba7f7acde48001122';if(!data.cases.length){$('loadEvidence').disabled=true;$('evidenceMode').textContent='未找到已保存的 2Wiki 实验，实时检索匹配到标注时仍可显示。'}}catch(e){$('evidenceMode').textContent='证据视图未连接，请重启后端后刷新页面。'}})();
