# MS MARCO 前 100 万篇文档的认证材料制备

## 目标与口径

沿用已有的两张 Wave16、M24、efConstruction80 GEM 图。MSMARCO128 使用 ColBERTv2，MSMARCO1024 使用 BGE-M3，文档编号均为原始 passage ID 0–999999。两组按原始查询 ID 对齐，保留各自真实 token 数、向量和索引遍历顺序。认证对照为同一查询在同一张图上的定点 GEM。两个数据集各自产生 Raw、逐 token VIDA、基础 Block、倒排 Block 四种当前发布材料。

| 数据集 | 原生 index.v3 的 SHA-256 | 文档 token 总数 | 查询 |
|---|---|---:|---|
| MSMARCO128 | `4e1b6b6df0f9098a144c2ff4202343b6b01c61ad6d981290a93306c0a3c9cdf9` | 67,162,608 | 6,980 条，每条 32 个 token |
| MSMARCO1024 | `3ec7a74ec836c069d4a82d2e2949b9805c0846cac0146679b0ad373f02036230` | 82,870,265 | 6,980 条，每条 3–39 个 token |

## 实施顺序

1. 从索引备份 02、04 导入经过 SHA-256 核对的原生图，保留图内码本、入口、文档编码、簇名单及有序邻接表。逐分片绑定原文档向量、长度和文档 ID。按同一组原始查询 ID 整理向量与偏移量，并保存每条查询的原始行号。复查两种编码器的查询文件原始顺序。
2. 从签名源和查询本身取得维度、文档长度上限及查询长度策略。保留原有 LoTTE 和 sample 的固定长度语义。新的变长查询按实际 token 进行选择簇、打分、精排及证明和验证。码本块高 8，文档块高 128。
3. 在各自目录生成输入清单、签名快照、磁盘定点分片、逐 token 和文档分块承诺、四棵文档认证树及发布包。两个 Block 方法共用合并码本，倒排版另有簇名单及目录。完成文件只在数据写完并校验后发布，重启时核对输入身份及已生成文件。
4. 以原始 FP16 分片和原生图独立执行定点查询，核对四种方法的候选、排序或其认证摘要。覆盖 1024 维最短、最长查询和长文档。重新打开磁盘发布材料再验一次，同时跑既有 sample 回归。
5. 分别记录材料位置、签名身份、文件数量、字节数、代码版本和实跑结果。512 条或全部查询的正式时延实验可直接使用通过验收的材料。

## 在 CSR38 上运行

仓库根目录是 `/tmp/local/csyhzhou/auth-gem-msmarco.Tu03hiqG`。下面用 Bash，所有相对路径从仓库根目录解析。新副本可按仓库 README 的 Linux 构建步骤生成 `artifacts/acceptance/target/release` 和 Python 虚拟环境。导入时需要能读取外部原始数据。

```bash
py=artifacts/acceptance/venv/bin/python
src=/tmp/local/csyhzhou
graphs=$src/test_rag
colbert=$src/dataset/GEM_ColBERTv2_MultiVector_128D_FP16/msmarco_gem
bge=$src/dataset/MSMARCO_BGE-M3_MultiVector_1024D_FP16_First1M
mapping=$graphs/gem-msmarco-first1m-colbertv2-20261017T070318Z/data/qdata/query-row-mapping.json

"$py" scripts/artifact.py import --dataset msmarco128 \
    --graph "$PWD/msmarco128.index.v3" --vectors "$colbert" --query-map "$mapping"
"$py" scripts/artifact.py import --dataset msmarco1024 \
    --graph "$graphs/gem-msmarco-first1m-bgem3-local-20261019/graphs/local/index.v3" \
    --vectors "$bge" --query-map "$mapping"
```

第一条命令中的图来自索引备份 `02_msmarco_1m_colbertv2_128d_local_wave16_M24_efc80/graph/index.v3`。程序会核对图和查询文件的 SHA-256，检查每个文档的 token 数与图一致，再使用图中已有的码本、簇归属和边。

### 第一次制备与后续测试

```bash
for dataset in msmarco128 msmarco1024; do
    "$py" scripts/artifact.py prepare --dataset "$dataset"
    "$py" scripts/artifact.py reference --dataset "$dataset" --plan unified-smoke
    "$py" scripts/artifact.py benchmark --dataset "$dataset" --plan unified-smoke
done
```

`unified-smoke` 对齐第 0、218、1731 行，原始查询 ID 分别为 1000000、1013114、1089945。ColBERT 的长度均为 32，BGE 分别为 7、3、39。每条查询执行四个完整请求，并核对客户端验证、原生执行摘要、候选数、排名及三个阶段的矩阵摘要。

把上面的 `reference` 和 `benchmark` 两条命令改用 `unified-prefix512`，即可对齐前 512 条查询，每种方法各跑一次，共 2,048 个完整请求/数据集。用 `unified-full` 可运行全部 6,980 条。三个计划共用同一套认证树，已有原生参考按查询和签名快照复用。正式结果写入新建的 `results/<dataset>/<run>/`。

### 哪些文件需要保存

| 相对每个数据集工作目录的路径 | 内容和用途 |
|---|---|
| `inputs/`、`input-bindings.json` | 原生图、原始查询、行号映射、文档向量分片和 SHA-256。 |
| `inputs/offline.compact`、`inputs/trusted.json` | 服务端快照与签名索引身份。源清单签署维度、长度策略、原始码本和图。四种方法分别签署各自使用的承诺。 |
| `native-material/` | 定点向量、逐 token 承诺、按每 128 行分块的承诺、叶子哈希及分片校验回执。 |
| `bundles/`、`public/` | 四个布局的树和签名包、两个 Block 共用的码本承诺、VIDA 的码本逐行承诺、倒排版的簇目录及名单。 |
| `release-files.json` | 逐文件长度和 SHA-256。核对每片的行数、块数、文档叶子数、码本根和文档根。 |
| `native-queries/`、`native-reference.jsonl` | 已执行查询的原生定点结果。查询的 VO 在正式执行时重新生成。 |

`owner-private/owner.key` 供所有者重新签名时使用。测试机器使用公开签名材料即可运行。首次跑前 512 条时只需补算这批查询缺少的原生参考。更换索引、文档向量或签名布局时，需要按新输入制备。

### 从备份恢复

本地备份根目录为 `F:\GEM_Auth_Materials\msmarco-first1m-wave16-20261125`，两个子目录分别对应一套发布。备份保存制备产物、图、查询和输入清单。大体积原始 FP16 文档向量继续使用原始数据目录。把相应备份放到 Linux 机器可读的位置后，在一个新的仓库副本运行下面两条命令。将 `backup` 设为该副本可读的单个数据集备份目录，`vectors` 设为上例中的原始数据目录。

```bash
"$py" scripts/artifact.py import --dataset "$dataset" --source "$backup" --vectors "$vectors"
"$py" scripts/artifact.py benchmark --dataset "$dataset" --plan unified-smoke
```

恢复时逐文件核对备份与原始输入，重验签名，从已有的认证树和承诺运行查询。新的查询范围可再用 `reference` 增补。

如果从本机迁移，128 维原始向量位于 `C:\GEM_ColBERTv2_MultiVector_128D_FP16\msmarco_gem`，1024 维位于 `F:\MSMARCO_BGE-M3_MultiVector_1024D_FP16_First1M`。已从这两个目录逐一读取 40 和 317 个 FP16 分片，并核对查询文件，SHA-256 均与 CSR38 使用的输入清单一致。

## 验收口径

每个数据集单独验收。百万篇文档的全部分片必须齐全，四种签名材料都能加载，真实查询必须通过客户端验证，候选和排序与原生定点 GEM 一致。

## 本次实际结果

CSR38 使用代码提交 `29bb755` 完成了两套百万文档材料的制备。每套先在制备目录里跑三条真实查询，每条分别执行 Raw、逐 token VIDA、基础 Block、倒排 Block。随后在一个新目录用公开签名材料恢复，用同一可执行文件把相同的 12 个请求再跑一遍。两个恢复目录都没有所有者私钥。

| 数据集 | 语料分片 | 发布文件 | 发布文件总大小 | 首次查询验收 | 恢复后复测 |
|---|---:|---:|---:|---:|---:|
| MSMARCO128 | 40 | 374 | 21,053,853,829 字节（21.05 GB） | 12/12 通过 | 12/12 通过 |
| MSMARCO1024 | 317 | 2,590 | 176,362,038,412 字节（176.36 GB） | 12/12 通过 | 12/12 通过 |

表中大小按 `release-files.json` 统计，包含服务端快照、定点向量、承诺、认证树和公开签名。原始 FP16 向量、图和查询另计。F 盘备份逐文件核对了长度和 SHA-256。两个数据集的签名快照分别为 `2f704bdbb56507a988971496309e9a1e04649cd5861cec6f2f496d75d27470bd` 和 `22969a15e75cea9447499bf6a451c77e1a6cb9451d6f9e07e4693ab746e226d9`。

三条查询都使用 `cluster_top_t=4`、`ef_search=1024`、`rerank_k=1024`、`k=100`。每种方法每次都得到 1,024 个候选，并返回与原生定点 GEM 相同的前 100 篇文档及顺序。两个维度的原生参考均从原始向量独立重算，两次输出逐字节相同。

| 原始查询 ID | 对齐后的行号 | 128 维查询 token 数 | 1024 维查询 token 数 | 128 / 1024 维候选中最长文档的 token 数 |
|---:|---:|---:|---:|---:|
| 1000000 | 0 | 32 | 7 | 170 / 250 |
| 1013114 | 218 | 32 | 3 | 186 / 240 |
| 1089945 | 1731 | 32 | 39 | 200 / 189 |

查看完整请求的记录时，`server_phases.candidates` 是服务端实际得到的候选数，`server_phases.ranked` 是返回数。顶层 `candidate_count` 记录随请求传入的候选数，完整查询只传 query，该字段为 0。

Rust 测试通过 146 项、失败 0 项、忽略 4 项，Python 测试通过 6 项。逐请求记录、签名文件、原生参考、恢复复测、备份回执和回归测试摘要均已归档。[下载本次验收证据](evidence/msmarco-first1m.zip)

正式测试可以直接复用这些材料。当前每个数据集保存了上述 3 条原生参考，前 512 条性能实验另用 `unified-prefix512` 运行。
