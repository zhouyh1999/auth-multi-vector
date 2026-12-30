# GEM 多向量认证集成版 R4

请先阅读 [R4 正确性审查与回归记录](docs/GEM认证R4正确性审查与回归.md)。协议版本为 4，需从原始索引和文档重新发布快照。默认 `Exact` 对每次固定容量切分求最小割权，最坏时间随簇规模呈指数增长。大库若明确选择 `Hybrid`，超过 32 个成员的子问题只做近似求解，报告中应单独标注。

本工作树的正式方案从 [GEM 认证集成版使用与验收](docs/GEM认证集成版使用与验收.md) 进入。[实现任务书](docs/GEM认证代码实现任务书.md) 列出模块、依赖和验收条件。

正式测试入口是 `gem-v2-e2e` 包中的 `gem-integrated`。发布与查询分开执行。使用逐簇 EP-PPR、Proj-Fold、联合码本 Block 和 Q0 候选 Block。对照组复用同一套真实文档承诺。随附的 [发布计划](docs/plans/publish.json) 与 [请求计划](docs/plans/run.json) 可直接运行。

旧的 `gem-v2 bench` 仍用于稀疏联调。下方保留原有 TLS 首访和历史实验说明，其中的历史包校验、默认方案和性能数据只适用于对应版本。

---

# GEM 首次访问认证检索

这个 workspace 在已发布的多向量索引上执行确定性定点 GEM。每次请求都通过新的 TLS 1.3 连接获取签名清单。服务端生成验证对象（VO），客户端独立验证并重放检索。随包样本可以从原始向量、图和码本生成全部认证材料。

归档解包后，可先执行 `python3 tools/check_package.py` 核对源码、样本、夹具和离线依赖，再用 `sha256sum -c docs/result-manifest.sha256` 核对随包运行记录。

## 从零运行样本

在 Linux x86-64 上解包并进入本目录。验收使用 Oracle Linux 8.10（RHEL 8.10 兼容）、Rust/Cargo 1.91.0、GCC/G++ 8.5、CPython 3.10.21、Bubblewrap 和 iproute。解释器需要 venv、pip 和 TLS 1.3。系统工具链须已就绪，项目及绘图依赖全部随包。下列命令从空的 `artifacts/` 构建 release 和测试目标、离线安装 wheel，然后执行 16 次样本请求。默认运行四个统一文档树布局，并从诚实的完整查询 VO 生成定向拒绝用例。历史冻结 VO 另有 52 项拒绝测试。

```sh
export PYTHON_BIN="$(command -v python3.10)"
chmod +x third_party/native/bin/openssl
bash scripts/isolated.sh bash scripts/acceptance.sh all
```

`isolated.sh` 只挂载本副本及系统和工具链，建立仅有回环的网络命名空间。已构建的副本可直接运行以下命令。每次 `test-e2e` 创建新的运行目录、端口、证书和令牌，结束时关闭该来源。终端打印本次目录及核对数，失败返回非零。

```sh
py=artifacts/acceptance/venv/bin/python
bash scripts/isolated.sh "$py" scripts/artifact.py test-e2e --dataset sample
bash scripts/isolated.sh "$py" scripts/artifact.py report --dataset sample
```

如已在只含本副本的离线容器内，可分别执行 `bash scripts/acceptance.sh build`、`tests`、`sample`。先把 `PYTHON` 指向预装的 CPython 3.10，设置 `CARGO_HOME="$PWD/artifacts/acceptance/cargo-home"`、`CARGO_TARGET_DIR="$PWD/artifacts/acceptance/target"`、`CARGO_NET_OFFLINE=true`、`PYTHONNOUSERSITE=1`、`LD_LIBRARY_PATH="$PWD/third_party/native/lib"`，将 `$PWD/third_party/native/bin` 放在 PATH 首位。验收脚本中的 build 同时初始化 venv。按阶段复验可保留相同工作目录，验证干净构建时请使用新副本。

## 运行 MS MARCO

`msmarco128` 和 `msmarco1024` 使用同一组前 100 万篇文档和按原始 ID 对齐的查询。已有发布材料可以载入后复跑四种方法。导入原始图、制备与恢复命令、真实查询验收记录见 [MS MARCO 认证材料](docs/msmarco-materials.md)。

## 运行 LoTTE

`dataset/lotte/files.json` 列出导入的 900 个常规文件、长度及 SHA-256。准备一个包含 `inputs/` 和 `native-material/` 的只读来源。导入在有来源可见的环境运行，随后只在新副本里执行。源数据约 149 GB，导入程序逐文件复制与验哈希，支持重试。完整输入来源、图和认证结构的边界见[数据说明](dataset/lotte/README.md)。

```sh
py=artifacts/acceptance/venv/bin/python
"$py" scripts/artifact.py import --dataset lotte --source "/path/to/acquired-lotte"
run() { bash scripts/isolated.sh "$py" scripts/artifact.py "$@"; }
run validate-data --dataset lotte
run prepare --dataset lotte
run reference --dataset lotte
run test-e2e --dataset lotte --plan unified-smoke
run benchmark --dataset lotte --plan unified-prefix512
run audit --dataset lotte
run report --dataset lotte
```

| 计划 | 查询 | 每条查询的请求 |
|---|---|---|
| unified-sample | 合成 query 0 | 四种方法 × 四种范围，各一次 |
| unified-smoke | LoTTE 0、2857 | 四种方法 × 四种范围，各一次 |
| unified-prefix512 | 冻结顺序的前 512 条 | 四种方法的完整请求，共 2,048 次 |
| unified-full | 冻结顺序的全部 2,931 条 | 四范围、预热与重复沿用 `tests/fixtures/lotte/full-plan.json` 执行 |

样本默认使用 `unified-sample`，LoTTE 默认使用 `unified-smoke`。去掉 `unified-` 前缀即可显式运行历史四方案。

`audit`、`report` 默认选择当前数据集最近结束的运行，可用 `--run results/lotte/<运行目录>` 指定。配置中的路径相对于新根。样本默认 4 个 Rayon 线程，冻结 LoTTE 要求 16 个。显式划分资源可在隔离命令前加 `taskset -c` 和分配到的 CPU 列表。

### 只拿交付包复核本次运行

交付包中保留了每次正式请求及其来源回执。可直接读取冻结材料重审记录，无须导入 149 GB 数据或重新构建同字节的二进制。以下命令中的 SHA-256 来自本次实际执行的 release。复核已有记录和重新执行检索分别由 `audit` 和 `benchmark` 完成。

```sh
release_sha=3d4ceebbd332440fb2859b7ef4bbf9868d5939a28cfd86dff6506e0f639409d3
run audit --dataset lotte --run results/lotte/prefix512-hg0oo473 --recorded-binary "$release_sha"
bash scripts/isolated.sh "$py" tools/check_native.py results/native/lotte-reference.jsonl.gz \
    results/lotte/smoke-6azegpv9 results/lotte/prefix512-hg0oo473
```

## 只测 GEM 查询的 Recall

在 Linux 上，使用已经准备好的 `inputs/offline.compact`、查询、原始向量分片，以及同一语料的全库精确 Top-400 NPZ。将 `GT_DIR` 指向三份 NPZ 所在目录。程序默认读取 `artifacts/<dataset>/`，也可以用 `--work DIR` 指定已有数据目录。

```sh
cargo build --release --locked --offline --bin gem-recall
py=artifacts/acceptance/venv/bin/python
"$py" scripts/recall.py --dataset lotte --gt "$GT_DIR/lotte128.npz" \
    --rows 0,2857 --setting 4,1024,1024 --setting 4,1024,256
"$py" scripts/recall.py --dataset msmarco1024 --gt "$GT_DIR/msmarco1024.npz" --sample 256 --seed 42
```

`--setting T,EF,RERANK` 可重复指定，分别表示每个查询 token 的选簇数、图搜索宽度和重排候选数。默认返回前 100 篇，以 `(4,1024,1024)` 为基准扫选簇数 2/4/8/16、搜索宽度 1024/2048/4096，并在宽度 2048 下扫重排数 256/512/1024/2048。可用 `--k` 和 `--at` 指定返回数和 Recall 截断位置，例如 `--k 400 --at 10,100,400`。每组均须满足 `K ≤ RERANK ≤ EF`。查询选择支持 `--rows` 指定标准行号、`--prefix 512`、`--sample N` 和 `--all`。

每次成功运行都会在 `results/<dataset>/recall-*/` 保存 `summary.csv`（每组参数、每个 K 的平均 Recall）、`per-query.jsonl`（原始查询 ID、编码行号、排名和各 K 的命中数）、`plan.json` 和 `index.json`。每条查询以返回前 K 与精确前 K 的共同文档数除以 K，再对选定查询等权平均。程序按查询复用码本打分、相同搜索宽度与选簇数的图遍历，以及重复候选的定点 MaxSim 分数。本入口用于测召回率，端到端延迟由认证 benchmark 单独测量。

## 当前比较的四种方法

| 方法 | 线路值 | 每篇文档的重排材料 | 簇归属的认证位置 |
|---|---:|---|---|
| `raw_unified` | 10 | 按 token 排列的定点坐标 | 文档叶的归属字段 |
| `vida_per_token_unified` | 11 | 每个 token 一个向量承诺 | 文档叶的归属字段 |
| `block_base` | 15 | 每个 128-token 文档块一个承诺 | 文档叶的归属字段 |
| `block_postings` | 16 | 同样的块承诺 | 独立的粗簇倒排树，每簇一个叶子 |

每种方法只有一棵参与在线文档验证的二叉 Merkle 树，每篇文档一个真实叶子。叶子按布局绑定文档 ID、真实 token 数、适用的簇归属、细量化码、邻接表和重排材料。客户端用一份多叶证明核对本次打开的文档。倒排版将归属认证放在簇倒排树上，服务端发送入选簇的完整名单和共享路径。入口表由源快照中的签名摘要认证。

Raw 在客户端从两本码本的坐标重算，VIDA 对每本码本按查询 token 验证 IPA。两个 Block 布局都使用版本 2 清单。所有者核对原始码本的签名材料，将粗码本的行放在前面、细码本的行接在后面，每 8 行生成一个块承诺，最后一块按需补零。两个逻辑阶段指向同一份静态材料。签名清单绑定材料根、包含两个真实行数的源快照、文档根及适用的倒排根。[码本构建](crates/authentication/src/joint_codebook.rs) · [签名布局](crates/authentication/src/unified.rs)

完整 Block 查询的 VO 携带一套码本承诺、一张分数表和一份投影 IPA。客户端验证后，按每个查询 token 和签名行数切开粗、细分数，用于选簇和图搜索。候选文档仍按每块 128 个 token 单独验证精排。单独请求 `coarse` 或 `fine` 时也验证同一份完整码本，只返回所选阶段的结果，因此两项独立诊断的耗时都包含统一码本的开销。`rerank` 请求只验证给定候选。运行记录的 `codebook_openings`、`codebook_projections` 和 `codebook_rows` 给出实际发送的码本数、投影证明数及总行数。[服务端与验证器](crates/authentication/src/unified_query.rs)

已有数据直接运行常规 `benchmark` 即可从 v1 重新签发两个 Block 布局。也可依次运行 `bundle-owner DATA DATA/bundles` 和 `first-visit publish DATA/bundles DATA/public`。两个 Block 布局共用 `bundles/codebook-<根>.bin`，原有文档材料、文档树根及簇倒排根继续使用。首次访问通过 TLS 获取本次布局的签名清单。

[512 条真实查询的新旧 Block 实测及块高选择](docs/block-codebook-v2.md)

### 归档的两个分开证明的 Block 布局

Git 标签 `archive/block-separate-codebooks-v1` 指向提交 `e20bde8`，保存了基础版和簇倒排版原有的粗 8、细 32、精排 128 实现及验证器。要复现旧结果或验证 v1 VO，可执行 `git worktree add --detach ../auth-gem-block-v1 archive/block-separate-codebooks-v1`，在该工作树用同一份源数据独立准备和运行。常用名称和线路值沿用上表，签名布局版本和摘要区分新旧协议。[v1 文档树设计](docs/unified-document-tree-plan.md) · [v1 验收记录](docs/evidence/unified-document-trees.json)

## 历史方案和验证入口

| 名称 | 线路值 | 三个阶段怎样验证 |
|---|---:|---|
| raw | 0 | 验证坐标和文档 ID Merkle 开启，在客户端用定点内积重算表 |
| vida_per_token | 1 | 对每个查询 token 验一个维度 128 的 Spring IPA，每阶段 32 个 |
| vida_batched | 2 | 对材料行轴和查询 token 轴使用独立挑战，每阶段验 1 个 IPA |
| block_fast | 5 | 粗、细、重排块高分别为 8、32、128，验块聚合、投影 IPA 及各 token 等式 |

`block_fast` 的完整查询按入选粗簇验证图剪枝。`prepare` 从已签名索引里的文档簇编号生成完整的倒排名单，核对文档树根后，由离线的 `bundle-owner` 使用现有材料所有者密钥签署名单树根。首次 HTTPS 获取返回该根。VO 携带签名、入选簇的压缩文档 ID 名单及一份共享 Merkle 证明。客户端从已认证的粗码本得分选簇，检查各入口属于自己的簇，再用名单并集判断每个邻居是否通过剪枝。文档树只打开实际参与打分的文档，展开节点的邻接表仍要验证。[名单的构建与验证](crates/authentication/src/cluster_postings.rs)

已有准备材料首次执行 `benchmark` 时会补建并发布簇目录。直接使用 Rust 二进制时，依次运行 `bundle-owner DATA DATA/bundles` 和 `first-visit publish DATA/bundles DATA/public` 即可升级。旧版发布包与冻结 VO 可按原逐文档格式复核。运行记录的 `wire_parts.cluster_postings_bytes` 包含签名、名单、路径及其编码，`server_phases.opened_documents` 给出实际打开的文档数。[新旧 VO 字节与兼容性实测](docs/evidence/block-fast-cluster-postings.json)

1. [measure_visit](crates/authentication/src/measure_visit.rs#L116) 开始连续计时并发起 HTTPS 获取。[verify_visit](crates/authentication/src/first_visit.rs#L42) 使用所有者公钥验签，当次返回的索引与阶段摘要绑定后续请求。
2. [PopulationService::server](crates/authentication/src/population_serve.rs#L369) 接收序列化请求，在完整索引上检索并生成结构和各阶段的 VO。
3. [e_full_client_pinned](crates/authentication/src/full.rs) 绑定请求、来源、签名和图 multiproof。[e_client_inner](crates/authentication/src/e2e.rs#L557) 验证材料和表值。
4. [replay_fixed_search_v3](crates/gem-search/src/v3/fixed.rs#L148) 用认证后的入口、细码、邻接和表重放图搜索。完整验证核对精确披露集合、候选 ID 和真实长度。[rerank_fixed_matrices_v3](crates/gem-search/src/v3/fixed.rs#L183) 执行 MaxSim，与 VO 中有序的文档和距离逐项比较。单阶段 rerank 的输入是预先选出的候选。
5. 客户端返回接受结果后，[计时器](crates/authentication/src/measure_visit.rs) 才将其与计时外原生参考核对。[审计器](scripts/artifact/audit.py) 再逐条匹配 TLS 回执、清单、方法、布局及字节/时间分项。

## 输入、输出与时间口径

[样本格式和预期结果](dataset/sample/README.md) · [准备与发布](scripts/artifact/data.py) · [快照共用代码](crates/gem-cli/src/full_snapshot.rs) · [配置](config.toml)

`artifacts/<dataset>/` 保存导入与准备的材料、签名、`bundles/`、可信发布 `public/` 和原生参考。每次运行在 `results/<dataset>/<plan>-*/` 下产生计划、每查询一份 JSONL、`records/identity.json`、完成状态、来源回执及 `audit.json`。每条记录含方法/范围、阶段与完整执行摘要、实际字节数、计时分项及回执 ID。报表写出 `per-query.csv`、`summary.csv`、`latency.svg`。先按查询取正式重复中的中位数，再跨查询等权汇总。对两个只读历史归档使用 `bash scripts/isolated.sh "$py" tools/history.py --plot`。

可信清单获取、请求编码、服务端执行及客户端验证都使用实测墙钟。连续事务时间含编排开销；检索请求和 VO 在进程内跨序列化边界，传输时间按 `(request_bytes + response_bytes) / 37500` 毫秒折算（300 Mbps，额外 RTT 为零）。建库和参考核对在计时之外。此次回环数据用于检验正确性，历史跨机数据保存在独立的报表中。

正式双机沿用相同的 Rust 获取和验签代码。来源主机在新根下建立本次专用的 `results/<run>/origin/`，以同一 Python 启动 `scripts/artifact/origin.py STATE PUBLIC --bind ORIGIN_IP --peer CLIENT_IP`。将新来源的 `connection.json`、`source-v1.pem`（在客户端命名为 `source.pem`）、`auth-token` 以及所有者认可的 `bundles/anchors.bin` 经可信配置渠道放在客户端本次 `RUN/client-runtime/`。在新根执行 `first-visit DATA PLAN RUN`（release 目标目录中的程序）。测试结束后在来源状态目录创建 `stop-source`，保存本次回执以便审计，销毁临时凭据。正式双机的地址和受信公钥由部署方配置。

[验收结果及限制](docs/acceptance.md) · [依赖、工具链与来源](docs/dependencies.md) · [核心测试迁移表](docs/tests.md) · [逐文件来源](docs/source-manifest.json)

