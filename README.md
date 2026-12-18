# 多模型向量检索实验室

武汉大学开源软件与技术课程 2026 · 课题 3 · 汪晓阳（2026282110080）、林子扬（2026282110004）

## 课程实验报告

| 个人报告 | 建议主责 | 独立验证 |
| --- | --- | --- |
| [汪晓阳 · 2026282110080](reports/汪晓阳_2026282110080.md) | 01–03 文档管理、模型配置、索引隔离与重建 | `python reports/wang_lifecycle.py` 演示两个索引的独立更新和事务回滚 |
| [林子扬 · 2026282110004](reports/林子扬_2026282110004.md) | 04–06 多模型检索、RAG 评估与证据可视化 | `python reports/lin_fusion.py` 比较单模型与排名融合，核查 Top-K 的影响 |

### 分工与答辩安排（建议）

- **汪晓阳，约 4 分钟。** 讲解 SQLite 表结构、嵌入适配、配置快照和语料签名。在独立演示库中修改文档，只重建其中一个索引。用临时库模拟写入失败，核对原向量和索引仍然一致。对应代码为 `app.py` 中的 Store、`local_embeddings.py` 和 `static/management.js`。
- **林子扬，约 4 分钟。** 接手同一问题的分组排名，讲解如何用支持段落与短答案评分。在 06 区回放第 44、54 题，解释不同模型漏掉哪一跳。用离线脚本对照排名融合的得失。对应代码为 `benchmark_2wiki.py`、`rag.py`、`evaluate_rag.py`、`evidence.py` 和 `static/evidence.js`。
- **两人联调，约 1 分钟共同总结。** 约定同一语料签名和分块参数。汪晓阳检查索引版本、块 ID、段落 ID、排名与字符范围，林子扬按问题 ID 核对支持段落、生成引用及得分。共同说明实验样本范围和未验证的结论。以上安排用于明确主讲与复核边界，开发贡献以实际记录为准。

在仓库根目录运行 `python reports/summarize.py`，可离线复核 60 题、3 个模型的[逐题指标](reports/metrics.csv)。以上三条脚本命令都无需密钥或模型权重。原始实验库和模型缓存未纳入版本管理。

网页使用云端模型时，可在第 04 区直接填写检索 API Key，在第 05 区填写生成 API Key。下文早期版本中的环境变量配置仍适用于命令行评测。

## 运行

需要 Python 3.10+，使用内置词法基线时无需安装第三方依赖。以下命令已在 Windows 验证，Linux 仍待实机验证。

```sh
python app.py
```

打开 http://127.0.0.1:8000 。更换端口：`python app.py --port 8010`。
数据库默认保存在项目 `data/ossta.db`，可使用 `--db` 指定路径。

体验顺序：添加示例资料 → 为两个离线基线分别建索引 → 勾选两个索引 → 输入同一个问题运行对比。

## 当前实现

- 单一共享语料库，文档增删改查；粘贴文本、导入 UTF-8 TXT/Markdown。
- 两种确定性词法哈希基线（分词/字符二元组），均为 256 维。它们不是语义嵌入模型，不能据此声称真实模型效果提升。
- 添加、查看、修改和删除本地 SentenceTransformers 与兼容 OpenAI 的嵌入模型配置，支持查询和文档前缀、本地模型版本、运行设备、批大小与 API 输出维度。内置哈希基线只可重命名。
- 各索引独立保存模型配置快照、语料签名、分块参数、向量维度、文本块位置。模型配置删除后已有索引仍可使用快照。
- 索引支持创建、查看、一键重建和删除。重建会保留索引 ID、名称、分块长度与重叠长度。
- 文档变化后索引过期，禁止继续检索；删除文档同步清理其向量。
- 同问题在 1–4 个索引查询，展示文本块、余弦分数、耗时和两索引 Top-K 集合 Jaccard。
- 对比时检查语料和分块配置是否相同。Jaccard 衡量结果集合重合度，不衡量准确率。

## 修改模型与重建索引

1. 在「02 / 嵌入模型」选择「修改配置」，修改后点击「保存修改」。模型 ID 在这里指嵌入服务或本地模型标识，数据库中的模型记录 ID 保持不变。修改显示名称不会改变已有索引名称。
2. 密钥框不回显旧值。同一地址留空保留原有密钥，改用新地址时需为该地址单独提供密钥，原来的密钥与环境变量配置不会自动转给新地址。第 04 区为索引填写密钥时，请按接口地址分别设置。
3. 在「03 / 独立索引」检查状态。「旧配置」表示现有索引仍用旧快照检索。「语料已过期」表示文档已变更，重建前无法检索。若模型配置已经删除，重建沿用索引快照。
4. 点击目标索引的「一键重建」，系统使用当前文档和最新模型配置，仅替换这一个索引。云端重建会先确认接口地址，已缓存的文档批次可以复用，其他批次可能产生费用。重建不会改写已有实验报告和历史回放文件。

后端通过 `PUT /api/models/{id}` 更新模型，通过 `POST /api/indexes/{id}/rebuild` 重建索引。后者在编码完成后重新核对文档、模型和目标索引，在同一 SQLite 事务内更新快照与向量。若编码或写入失败，不会用不完整结果替换原索引，已经过期的索引仍需重建。

## 接入真实嵌入服务

在模型表单填写服务名称、服务端模型 ID 和基础地址（例如本地服务 `http://localhost:1234/v1`）。程序向基础地址下的 `/embeddings` 发送 `model`、`input` 和 `encoding_format: float`，读取 `data[].index` 与 `data[].embedding`。

协议参考：https://developers.openai.com/api/reference/resources/embeddings/methods/create

如需使用环境变量鉴权，可在启动服务前通过 PowerShell 设置。

```powershell
$env:OSSTA_EMBEDDING_KEY = '在本机填写密钥'
python app.py
```

Linux：`export OSSTA_EMBEDDING_KEY='在本机填写密钥'`，然后启动程序。
网页也可以直接填写 API Key，仅在服务运行期间复用。真实接口会收到文档和查询，可能产生服务费用。
具体模型的查询前缀、文档前缀应遵循模型说明；初版不支持额外的自定义请求字段。

## 架构

```text
原始文档 → 按字符分块（保留偏移） → 嵌入适配器 → 独立索引
                                   ↑              ↓
用户问题 → 对应模型的查询编码 ────────┘      全量余弦检索 → 并排对比
```

原型使用 SQLite 持久化业务数据与每个索引的向量（JSON）；索引之间逻辑隔离。
检索为 Python 精确全量扫描，没有 ANN 加速，适合课程原型和小语料。后续可替换向量存储层为专用向量数据库，保留模型和语料版本约束。
分块当前以 Unicode 字符计数，不是 token 数；提供字符偏移而非 PDF 页码。
构建为同步请求，调用接口在数据库写事务之外执行，成功后原子保存索引；失败不产生半成品索引。

## 测试

```sh
python -m unittest -v
```

验证独立索引互不影响、语料变更拒绝旧索引、删除清理、模型快照、分块位置，以及模拟 HTTP 嵌入接口的结果排序与查询前缀。无需付费 API。

## 下一步

1. 导入 2Wiki/HotpotQA 文本，建立去重共享语料；标准答案和支持事实与检索输入分开保存。
2. 固定模型、语料、分块与问题集，计算支持段落 Recall@K、全部证据命中率。
3. 增加二维向量投影、标准证据与检索结果高亮。投影仅辅助理解，指标基于原始向量。
4. 接入固定生成模型，做带来源引用的 RAG 问答与答案 EM/F1。
5. PDF 解析、多知识库、后台构建任务与对比历史管理。

已提供 2WikiMultihopQA 共享语料测试脚本。已完成本地 BGE/E5 语义检索评估，已完成阿里云 API 实测，已支持生成问答，尚无二维向量可视化；首页示例仍为自编演示文本。
仅绑定回环地址，面向本机单用户开发，不提供公网部署所需的鉴权和并发任务管理。

## 提交前

两份个人报告分别按“姓名_学号”命名。课程要求使用国内托管平台，提交前应核对托管地址。代码采用 MIT 许可证，导入的数据集须单独保留其许可证与来源说明。


## 2WikiMultihopQA 测试

首次已运行 `python -B benchmark_2wiki.py`，输出位于 `runs/2wiki-smoke/`：

- `report.html`：可双击打开的指标表、前 8 个固定抽样问题、标准关系链与检索结果对照。
- `results.json`：协议、数据哈希、逐题结果与指标。
- `source_rows.json`：实际使用的原始样本缓存，用于复核与复现。
- `benchmark.db`：隔离的实验数据库，不修改默认工作数据库。

查看实验语料与索引：`python app.py --db runs/2wiki-smoke/benchmark.db`。

重新运行时指定新目录（需要访问公开数据源）：

```sh
python -B benchmark_2wiki.py --output runs/2wiki-repeat --pool 300 --questions 60 --seed 42
```

如需对完全相同的缓存复现，可以先把 `source_rows.json` 复制到新的输出目录；脚本会直接使用缓存。已有数据库的目录不会被覆盖。

当前实验从格式转换镜像 validation 前 300 个样本汇总全部候选段落，按标题和句子内容去重，再用 seed=42 抽取 60 个问题。语料规模为 2264 个段落，分块长度 1000 字符、重叠 100 字符，共 2546 块。支持事实、答案和关系三元组不进入检索输入。检索时只输入问题和公共语料。

Top-K 按块计数，Recall 按去重支持段落计数并逐题平均；检索到同一段落的多个块不会重复增加召回。全部证据命中率要求支持段落全部被召回。该指标是段落级，不保证每个支持句完整出现在命中块里。没有生成答案，不报告答案准确率。

首次结果：分词哈希 Recall@5/10 = 33.33% / 38.75%，全部命中@5/10 = 11.67% / 18.33%；字符二元组哈希分别为 27.08% / 34.17% 和 10.00% / 15.00%。仅用于离线词法基线和工程流程验证，不能与官方排行榜直接比较，也不能据此推断真实语义嵌入模型优劣。样本规模小且语料池取自开发集前缀，不代表全数据分布。

来源与引用：

- 原始项目：https://github.com/Alab-NII/2wikimultihop
- 格式转换镜像：https://huggingface.co/datasets/framolfese/2WikiMultihopQA
- Ho et al. (2020), Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps, COLING, pp. 6609–6625：https://aclanthology.org/2020.coling-main.580/

项目 MIT 许可证仅覆盖本项目代码；数据仍须遵循原始数据源及 Wikipedia 内容的相应条款，不能将下载的数据标为本项目原创或统一改为 MIT。`runs/` 已忽略，避免将数据缓存和实验数据库误提交到代码仓库。


## 本地 BGE + E5，以及阿里云 Qwen3 系列 API

已提供本地 SentenceTransformers 适配器，模型按名称、版本和设备缓存。首次加载会下载权重到 `data/models/`。预设固定模型仓库 revision，并配置了 BGE 查询指令与 E5 的 query/passage 前缀。本地编码禁止静默截断，超过模型 token 上限会提示缩短分块。

本项目虚拟环境启动方式（PowerShell）：

```powershell
.\.venv\Scripts\python.exe app.py --models models.local.json
```

如果在新机器运行，先 `python -m venv .venv`，再 `.\.venv\Scripts\python.exe -m pip install -r requirements-local.txt`。
Linux 对应 `.venv/bin/python`。默认本地使用 CPU；如自行安装匹配硬件的 CUDA 版 PyTorch，可将配置 device 改为 cuda。不要只因电脑有 GPU 就假定当前安装的 PyTorch 支持 CUDA。

网页支持一键添加本地 BGE/E5、填入阿里云参数。也可通过 `--models` 导入模型配置，启动导入按名称去重。如需更新已有模型，请在网页第 02 区修改配置，然后在第 03 区重建目标索引。

阿里云百炼使用 **text-embedding-v4**（Qwen3-Embedding 系列），不是聊天模型 qwen3，也不能声称它等同于开源 Qwen3-Embedding-0.6B。配置示例：`models.aliyun.example.json`；包含本地两模型的三模型模板：`models.three.example.json`。

必需参数：

| 参数 | 示例 |
|---|---|
| model | text-embedding-v4 |
| base_url | https://dashscope.aliyuncs.com/compatible-mode/v1 （北京旧域名，官方仍支持） |
| 新版北京业务空间地址 | https://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1 |
| API Key 环境变量 | DASHSCOPE_API_KEY |
| dimensions | 1024 |
| batch_size | 10，每次请求最多 10 条文本 |
| encoding_format | float，由程序设置 |

请在百炼开通模型服务，在对应地域创建 API Key，基础地址和密钥须匹配该地域。新版业务空间地址中的 WorkspaceId 在百炼控制台业务空间详情中查看。配置 JSON 只存密钥变量名，不存密钥本身。

```powershell
$env:DASHSCOPE_API_KEY = '在本机填写百炼密钥'
.\.venv\Scripts\python.exe app.py --models models.three.example.json
```

使用已有 300 样本缓存，测试两个本地真实模型：

```powershell
.\.venv\Scripts\python.exe -B benchmark_2wiki.py --models models.local.json --source runs/2wiki-smoke/source_rows.json --output runs/2wiki-local
```

设置密钥后同样测试三模型：

```powershell
.\.venv\Scripts\python.exe -B benchmark_2wiki.py --models models.three.example.json --source runs/2wiki-smoke/source_rows.json --output runs/2wiki-three
```

实验目录不能已有 benchmark.db，以避免覆盖历史结果。实验先建立全部模型索引，再预热查询编码，之后记录查询耗时；建索引耗时可能包含首次下载/加载，不等同于纯推理速度。API 查询耗时包含网络开销，不宜当成纯模型计算速度比较。

官方依据（查阅于 2026-12-11）：https://help.aliyun.com/zh/model-studio/embedding-interfaces-compatible-with-openai/


### 本地真实模型首次实测

结果位于 `runs/2wiki-local/report.html`、`results.json` 和 `benchmark.db`。与初次词法基线使用相同源数据 SHA256、语料、分块、seed 和 60 个问题。

| 模型 | Recall@10 | 全部支持段落命中@10 | 平均查询毫秒 |
|---|---:|---:|---:|
| BGE-small-en-v1.5 本地 CPU | 77.50% | 53.33% | 449.46 |
| E5-base-v2 本地 CPU | 77.08% | 51.67% | 790.54 |

耗时包含查询编码、SQLite JSON 向量读取和 Python 精确扫描，不是纯模型推理速度。60 题的微小差距不足以得出普遍优劣结论。阿里云 API 已于后续完成真实评估，结果见三模型对比章节。


### 本机业务空间配置与 API 稳定性

`models.aliyun.json` 与 `models.three.json` 使用本机业务空间地址，均不包含密钥，且已被 Git 忽略。使用示例配置运行命令行评测时，需要在启动进程的环境中设置 DASHSCOPE_API_KEY。

嵌入接口对限流、暂时性服务错误、超时和响应中断最多尝试 4 次。成功的文档批次向量缓存于 `data/embedding-cache/`，查询向量不缓存，以保留实际 API 查询耗时。缓存包含文档向量，不含鉴权头或密钥；服务端模型升级后应更换模型标识或清理对应文档缓存并重建索引。初次失败的 `runs/2wiki-aliyun` 目录没有完整评估结果，不应作为成绩引用。


### 三模型真实对比结果

三模型合并报告：`runs/2wiki-three/report.html`；逐题结果与协议：`runs/2wiki-three/results.json`；含三个独立索引的数据库：`runs/2wiki-three/benchmark.db`。

| 模型 | Recall@10 | 全部支持段落命中率@10 |
|---|---:|---:|
| 本地 BGE-small-en-v1.5 | 77.50% | 53.33% |
| 本地 E5-base-v2 | 77.08% | 51.67% |
| 阿里云 text-embedding-v4，1024 维 | 76.25% | 50.00% |

同一共享语料、分块和 60 个固定问题；本地和云端分开运行后按问题 ID 合并，已核对源数据哈希与标准证据。小样本差异不支持普遍性能排名。云端平均查询耗时约 3553ms，包含网络与 Python 精确扫描；不能直接解释为纯模型速度。没有生成答案，指标均为段落级检索指标。

启动含三个索引的页面：

```powershell
.\.venv\Scripts\python.exe app.py --db runs/2wiki-three/benchmark.db
```

网页可直接输入 API Key，也可使用环境变量 DASHSCOPE_API_KEY。密钥未写入项目配置或报告。本机配置文件为 `models.three.json`，包含已验证的业务空间地址，已被 Git 忽略。

云端独立评估结果在 `runs/2wiki-aliyun-retry/`；首次未完成的目录 `runs/2wiki-aliyun/` 不包含可引用的最终成绩。合并脚本使用：

```powershell
.\.venv\Scripts\python.exe merge_benchmarks.py runs/2wiki-local runs/2wiki-aliyun-retry --output runs/新的合并目录
```


## Qwen3.7-Plus 带引用的完整 RAG

现在提供 `/api/rag`：使用选定索引检索，再统一调用 `qwen3.7-plus-2026-05-26` 生成简短答案、证据说明与片段引用。网页第 05 部分可直接对比。生成配置在 `generation.json`（本机地址，不含密钥，Git 忽略），通用模板在 `generation.example.json`；启动可通过 `--generation-config` 指定其他配置文件。

参数固定为 temperature=0、max_tokens=512、enable_thinking=false、enable_search=false。系统提示要求只依据检索证据回答、忽略片段内的指令、证据不足时弃答。服务端校验 JSON 类型、引用编号范围、有效答案必须有引用；这只是结构校验，不证明引用内容在语义上支持答案。无重排序、无查询改写，也未加入迭代检索。

启动后可在网页中直接输入密钥。

```powershell
.\.venv\Scripts\python.exe app.py --db runs/2wiki-three/benchmark.db
```

`evaluate_rag.py` 读取已保存的检索结果，仅向生成模型提供问题和 Top-K 命中片段，不发送标准答案或标准证据标注；按同一顺序评估三组，最多并发 3 个生成请求。评估输出使用标准化的短答案 Exact Match 和 token F1，失败计零分，错误和弃答单独统计。不是官方全量基准成绩，也不衡量引用的语义真实性。

```powershell
.\.venv\Scripts\python.exe -B evaluate_rag.py --retrieval-results runs/2wiki-three/results.json --questions 60 --output runs/rag-qwen37
```

成功调用逐题保存到 checkpoint.jsonl，按提示词、配置、问题与片段计算请求哈希；相同输入续跑可复用成功结果，失败请求会重试。最终生成 results.json 和可直接打开的 report.html。若希望检验输出随机性，请使用新的输出目录。temperature=0 不保证服务端输出逐位确定。

本机真实接口验证已经成功返回快照模型 ID、答案与片段引用。旧章节中“尚未生成问答”的说明描述早期检索版本，不适用于本节新增的 RAG 功能。


### Qwen3.7-Plus 首次完整答案评估

60 个固定问题，每题 3 组检索上下文，共 180 份最终答案，使用同一快照生成模型。报告：`runs/rag-qwen37/report.html`，完整结果：`runs/rag-qwen37/results.json`。

| 检索模型 | 答案 EM | 答案 token F1 | 弃答数 / 60 | 最终错误数 |
|---|---:|---:|---:|---:|
| BGE-small-en-v1.5 | 40.00% | 43.28% | 24 | 0 |
| E5-base-v2 | 41.67% | 45.41% | 25 | 0 |
| 阿里云 text-embedding-v4 | 43.33% | 45.41% | 26 | 0 |

首轮有 7 次输出截断，成功答案保留，失败项续跑后全部得到可解析结果。生成模块现在遇到截断会增加一次要求更精简的重试，仍使用 512-token 上限；不是无限重试或提高输出上限。最终错误数为 0 不表示答案全部正确。

在这批数据中，向量检索召回较高不保证答案正确：生成模型还可能因证据不完整而弃答，或对已有证据理解错误。当前没有单独做引用语义真实性评估，也没有无检索或标准证据输入的对照组，因此不能据此证明 RAG 相对于直接回答的收益。

验证：21 项单元/集成测试、前端 JS 语法检查、RAG HTTP 路由检查及真实生成接口测试通过。生成模型的温度为 0 也不保证重复输出完全一致。


## 网页直接输入 API Key

网页的“密钥环境变量名”已改为“API Key”，可以直接粘贴密钥。新增模型提交后会清空密码框，密钥仅保存在当前服务进程内存，不保存到数据库、模型索引快照或报告，也不通过状态接口回传。重启服务后需重新输入；旧环境变量配置仍兼容。

对于已有 2Wiki 索引，在“02 / 嵌入模型”下方展开“给已有模型或 RAG 生成模型设置 API Key”，分别选择阿里云嵌入模型和 RAG 答案生成模型并保存密钥。更新密钥无需重建向量索引。两个目标可使用同一密钥，但需要分别保存。

升级代码后请重启 Python 服务并刷新页面。输入框不使用浏览器本地存储。23 项测试和前端 JavaScript 语法检查通过。


### 实验区域直接设置密钥

04 检索区域新增 API Key 输入框：填写后运行对比，会直接把密钥绑定到勾选的云端索引对应的模型，已有索引无需重建。05 RAG 区域新增生成模型 API Key 输入框。两个区域的密钥仅在当前服务进程中复用；不再要求网页用户设置环境变量。旧环境变量方式仅保留兼容。

更新代码后需要停止并重新启动 Python 服务，随后刷新页面；只刷新页面不会让运行中的 Python 加载新的后端代码。重启后重新输入密钥即可。缺少密钥时，提示会指向网页输入框。

相关回归测试已验证“旧索引未设置密钥 → 网页通过索引 ID 设置密钥 → 使用该密钥检索”的完整逻辑。共 24 项测试通过。


## 证据关系可视化

网页新增“06 / 证据关系可视化”：

1. 从 60 道已保存实验题中选题，选择历史结果 Top-5 / Top-10，点击“载入已有实验结果”。此流程不调用云端 API，无需密钥。
2. 查看数据集标注的实体关系图，以及三组模型的支持段落召回、全部支持段落命中和支持句覆盖情况。
3. 切换模型，点击证据节点查看原文；支持句用黄色高亮，并展示实际命中的文本块、字符范围和分数。
4. 绿色表示标准支持句完整覆盖，橙色表示只命中段落或部分支持句，红色表示标准支持段落未召回，灰色表示其他检索段落。灰色不表示内容完全无用，只表示它不是该题标注的支持段落。
5. 04 / 05 的实时结果会在操作完成后更新同一证据视图；页面明确区分历史回放与实时检索。

默认 Henry C. Lord 题适合讲解完整关系链；“Where was the director of film Thomas Jefferson (Film) born?”适合在 Top-10 比较模型证据遗漏（切换到 E5 或云端模型查看）。

标准答案、关系三元组与支持句只在检索/生成完成后用于独立对照，不加入检索或生成输入。任意自定义问题若没有精确匹配已有标注，会显示“无可用标准标注”，不会编造关系。原文缺失或修改时会提示标注与当前语料不一致。

新增 evidence.py 和静态 evidence.js，无额外运行依赖。26 项测试、真实 2Wiki 数据核对及浏览器关系图/模型切换/原文展开检查通过。升级后需重启后端并刷新网页。本阶段实现证据关系视图，未加入二维向量投影。
