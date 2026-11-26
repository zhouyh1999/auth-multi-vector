# 四种认证查询的正确性与端到端计时审查

## 结论

**可以开始四种方法的端到端计时。** 2026 年 11 月 26 日晚至 27 日凌晨，主库四种方法通过了随包样本、LoTTE128、MSMARCO128 和 MSMARCO1024 的正式查询入口。客户端验证、原生 GEM 对账与首次 TLS 回执逐请求一致。审查发现并修复了两个离线检查问题，均在计时区间之外。

| 数据集 | 测试查询行 | 完整查询 | 单阶段诊断 | 通过验证并匹配回执 |
|---|---|---:|---:|---:|
| 随包样本 | 0 | 4 | 12 | 16 / 16 |
| LoTTE128 | 0、2857 | 8 | 24 | 32 / 32 |
| MSMARCO128 | 0、218、1731 | 12 | 0 | 12 / 12 |
| MSMARCO1024 | 0、218、1731 | 12 | 0 | 12 / 12 |
| 合计 | | **36** | **36** | **72 / 72** |

真实数据的完整查询均使用每个 query token 选 4 个粗簇、`ef_search=1024`、`rerank_k=1024`、`k=100`。客户端重放得到的执行摘要覆盖候选和有序结果。两个 Block 在每次完整查询中各打开一份合并码本、验证一份码本投影证明。表内次数用于正确性验收，正式比较时延的 6,144 次完整请求另行运行。

另外，从两个 MS MARCO 的原发布目录只读复跑了 24 次完整查询。与独立副本逐条比较，执行摘要、各项签名根、请求及响应长度和 VO 字节分项全部相同，两轮各有独立回执。与上一轮保存的历史结果相比，三个真实数据集的 56 条记录在这些字段上也全部一致。

逐请求记录、TLS 回执、运行计划、签名清单、独立复算记录和测试日志已经取回本地。证据包还包含两个 MS MARCO 数据集前 512 条原生参考，可随仓库转交。压缩包 SHA-256 为 `c2faf63225a11e6b82cdfdadad7df51c19220d82803014f692412427b1090ee2`，已逐文件复核包内摘要。[下载本轮证据](evidence/authentication-e2e-readiness-834f9f8.zip)

## 审查计划

基线为本地主库 `518a48dd47d2beaf73e31510a170956cc5c0b23f`。固定数据集、查询向量、搜索参数和所有者签名快照后，客户端应能从收到的验证对象重放同一次定点 GEM 查询，得到与原生参考相同的候选和有序结果。全库精确 MaxSim Top-400 用于计算 recall，认证算法的正确性以同一张图上的定点检索为准。

| 检查 | 执行方式 | 通过条件 |
|---|---|---|
| 版本和材料 | 核对 Git、源码与构建配置、release 二进制、数据快照和独立参考身份。在独立结果目录运行 | 每次执行均可追溯到实际受审代码、签名根与查询 |
| 发布和客户端信任 | 从所有者发布签名材料开始，跟到客户端通过 TLS 取清单并验签 | 客户端核对源快照、布局、根、适用阶段和请求，并拒绝缺失或不一致的材料 |
| 四种认证 | 分别追踪 Raw 坐标重算、逐 token VIDA、基础 Block、倒排 Block 的查询和验证入口。检查粗细码本拼接、真实行数、重排块及簇名单 | 客户端核对被使用的材料、分数、候选和最终顺序。两个 Block 在完整查询中各只验证一份合并码本证明 |
| 查询边界 | 运行已有单元、集成与正式接收器回归，检查空入口、同分、负分、变长查询、末块补齐和阶段范围 | 合法查询按定义返回，验证器拒绝缺失或不一致的材料 |
| 真实查询对账 | 随包样本覆盖四种方法和四种范围。LoTTE128 使用查询 0、2857。两个 MS MARCO 使用对齐行 0、218、1731，逐条与原生 GEM 对账 | 全部请求完成客户端验证。执行摘要覆盖遍历和排序，每个请求对应一条新的 TLS 回执 |
| 计时与正式计划 | 逐条复算计时公式和 VO 字节，检查原生参考在计时区外、运行顺序、有效查询数、发布读取和结果留存。检查 512 条正式计划依赖 | 能区分同机事务耗时和带宽模型端到端耗时。正式运行前能固定主机、线程、原生参考与查询顺序 |

结果按检查项保留原始日志、逐查询记录及摘要。修复会在此记录触发条件、影响范围与复验结果。正确性样本只用于判断是否具备计时条件，正式性能排序须以配对实验为准。

## 代码审查记录

四种方法共享同一套定点 GEM 搜索语义。服务端对完整查询只接收查询向量和参数。客户端验证签名快照与布局，检查查询是否绑定到该发布，从认证过的分数表自行选簇，再按入口、邻接、簇归属及细码重放搜索。它对重放得到的候选验证精排材料，重新排序并逐项比较服务端声称的结果。相同距离时以文档 ID 决定顺序。空入口在重放时产生空候选，客户端在这条路径上也会检查响应结构。[布局签名](../crates/authentication/src/unified.rs) · [请求与客户端验证](../crates/authentication/src/unified_query.rs) · [搜索和同分顺序](../crates/gem-search/src/v3/engine.rs) · [空入口与定点精排](../crates/gem-search/src/v3/fixed.rs)

| 方法 | 本次沿代码核对的关键步骤 |
|---|---|
| Raw，10 | 从签名根验证打开的定点坐标和真实行数。客户端重算粗码、细码和候选文档的点积。簇归属在文档叶中。 |
| 逐 token VIDA，11 | 打开文档 token 的向量承诺。每个查询 token 都有自己的行权重和内积证明。证明绑定请求、分数表及有序承诺，客户端按查询的实际 token 数逐项验证。 |
| 基础 Block，15 | 同一份码本承诺按照先粗后细的顺序构建，块高为 8 行。客户端对每个查询 token 按签名的粗码字数切分分数表。文档按 128 行分块，单独验证精排证明，末块按真实长度参与计分。文档叶提供簇归属。 |
| 倒排 Block，16 | 码本和精排沿用基础 Block。额外验证所有者签署的簇目录、入选簇的完整文档名单及其 Merkle 路径，检查入口属于相应簇，再用已验名单重放每一个邻居的剪枝决定。 |

文档多叶证明检查 ID 排序、去重、路径消费和根。客户端还将实际披露的文档、细码、邻接、归属和重排材料与本次重放的读取集合逐项核对。有签名的叶子遗漏了本次查询所需字段，也不能通过查询验证。[多叶证明](../crates/gem-auth-v3/src/merkle.rs) · [算术与证明验证](../crates/authentication/src/e2e.rs) · [VIDA](../crates/authentication/src/vida_baselines.rs) · [合并码本](../crates/authentication/src/joint_codebook.rs) · [倒排证明](../crates/authentication/src/cluster_postings.rs)

完整查询和独立精排诊断有不同的输入约定。完整查询由客户端重放来确定候选，可返回经过验证的空集。单独调用精排诊断时，调用方须提供非空、升序、无重复的候选 ID。前 512 方案只调用完整查询。[输入约定与空结果校验](../crates/authentication/src/unified_query.rs)

发布时核对离线快照与数据集身份、所有者公钥、布局签名、根和材料清单。客户端从预配公钥和证书引导信任，每次新建 TLS 1.3 会话获取签名清单。验收针对与所选发布绑定的固定快照。样本与 LoTTE 使用实验用的密钥配置。[快照绑定](../crates/e2e-benchmark/lib.rs) · [发布与首次获取](../crates/authentication/src/first_visit.rs) · [数据准备与完整性检查](../scripts/artifact/data.py)

与上一版的记录交叉核对时，新制备的随包样本出现了不同的源快照 ID。签名代码和两份快照显示，所有者把制备程序 `gem-prepare` 的二进制 SHA-256 与输入清单一起签入来源信息。本轮与上轮的输入清单相同，制备程序的二进制摘要不同。用两份实际程序的摘要分别重算，都准确得到各自签过的来源摘要。两次样本的执行摘要、阶段根、倒排根以及请求和响应字节数均相同。正式对比四法时可直接复用同一份已封存的发布。[来源摘要的构造](../crates/gem-cli/src/full_snapshot.rs)

## 本轮修复

修复提交为 `834f9f84b06104fed14060dc4810cf550381778f`。两处改动都在离线复核工具中。相对基线，Rust 服务端、客户端、证明格式、实验计划和计时代码的 Git 差异为空。

1. 独立 Python 复算器能重放 LoTTE 查询 2857，但末尾只接受四个历史方法名，导致当前方法的 16 条诊断记录无法通过最后的覆盖检查。修复后，历史和当前两套方法都可以各自做完整的四方法、四范围对照。混用两套或缺格仍会失败。[独立复算器](../tools/verify_frozen_sample.py)
2. 原有计时审计只核对加总。比如一项出现负时长，另一项多出同样的时长，总数仍可能通过。现在它先检查每项时长有限且非负，检查请求、响应及 VO 分项的字节类型和取值，再复算总数。新增回归覆盖抵消的负值、无穷值、NaN 和无效字节。已有的 4,144 条仓库记录及上一轮发布包的 84 条记录全部通过此项复核。[计时审计](../scripts/artifact/audit.py) · [回归用例](../scripts/tests/test_artifact.py)

## 独立复算和边界测试

- **LoTTE128**。除核对冻结的原生 GEM 参考外，使用独立的 Python 程序重放查询 2857。它从原始材料重建了选簇、图遍历和精排，得到 1,024 个候选、有序 Top-100，以及与本轮 16 条记录一致的执行或阶段摘要。修复后的工具另外通过了历史四法的 16 条记录。另一个检查器读完 2,931 条原生参考，与本轮两条查询、四个范围、四种方法的 32 条记录全部对上。
- **MSMARCO128 与 MSMARCO1024**。使用新的参考缓存，从原始 FP16 分片重新计算行 0、218、1731 的原生 GEM 结果。独立的 NumPy 程序直接读查询和文档向量，用整数点积对每条查询的 1,024 个候选全部重算 MaxSim。六条查询共重算 6,144 个候选分数，逐项比对 Top-100 文档 ID、顺序和距离，600 个位置全部一致。这项独立复算覆盖精排，图遍历另由客户端重放并与原生执行摘要比较。
- **合法空结果与错误响应**。专用样本中，查询选中了四个没有入口的簇。四种方法都返回了通过验证的零候选、零结果。倒排版也验证了入选簇的名单。正常样本的正式接收器另拒绝了 Raw 13 项、VIDA 14 项、基础 Block 23 项、倒排 Block 25 项不一致响应，共 75 项。[空结果集成测试](../scripts/tests/test_preparation.py) · [正式接收器回归](../crates/authentication/src/unified_regression.rs)
- **工作区测试**。Rust 默认集 147 项通过，3 个耗时测试另在 release 模式运行通过。项目单列的一项历史 Raw 10k 测试需要专用的 10,000 文档、661 查询快照，本轮环境缺少该夹具。修复后的 Python 常规集 13 项通过，另外 5 项真实 MS MARCO 发布、材料和恢复测试在 CSR38 显式运行通过。本机与 CSR35 均核对了 5,605 个交付文件的 SHA-256。

### 重跑正确性审查

在 Linux 工作区根目录执行。构建与测试使用仓库锁定的 Rust 1.91.0、离线依赖和 Python 3.10 环境。大数据集命令需要先导入对应材料和原生参考，路径配置见仓库 README。本轮 CSR35 跑样本与 LoTTE，CSR38 跑两个 MS MARCO。[环境与准备步骤](../README.md) · [MS MARCO 材料说明](msmarco-materials.md)

```bash
python3.10 tools/check_package.py
bash scripts/isolated.sh bash scripts/acceptance.sh build
bash scripts/isolated.sh bash scripts/acceptance.sh tests
bash scripts/isolated.sh cargo test --workspace --release --locked --offline -- --ignored --skip real_lotte10k_independent_membership_and_all_query_search_oracle
bash scripts/isolated.sh bash scripts/acceptance.sh sample
py=artifacts/acceptance/venv/bin/python
bash scripts/isolated.sh "$py" scripts/artifact.py benchmark --dataset lotte --plan unified-smoke
bash scripts/isolated.sh "$py" scripts/artifact.py benchmark --dataset msmarco128 --plan unified-smoke
bash scripts/isolated.sh "$py" scripts/artifact.py benchmark --dataset msmarco1024 --plan unified-smoke
```

LoTTE 的 `tools/check_native.py` 接受 `results/native/lotte-reference.jsonl.gz` 和这次运行目录。逐步独立重放查询 2857 时，给 `tools/verify_frozen_sample.py` 传入 `offline.compact`、`trusted.json`、冻结的 `source.vo`，以 `--records` 指向这次运行的 `records/q2857.jsonl`。五个真实 MS MARCO 发布测试的入口是 `test_preparation.PopulationReleaseTests`，所需数据及用于复现真实旧分片、旧坏备份的环境变量见已有记录。[发布回归命令](release-integrity-regression.md)

## 正式计时口径

默认入口用同机内存中的序列化请求和 VO 调用服务端、客户端。首次获取签名清单确实经过回环 TLS。一次事务的墙钟 `transaction_wall_ms` 从首次取清单开始，到客户端完成验证和重放结束，包括请求编码、服务端处理、客户端处理及少量编排时间。准备材料、加载整库、预计算参考和查验原生结果均在计时区间之外。每次请求都重新取清单，服务端索引常驻内存，同一条查询在计时前会经过参考相关计算。[完整查询计时位置](../crates/authentication/src/unified_query.rs) · [运行次序](../crates/e2e-benchmark/serve_main.rs)

`modeled_e2e_ms = transaction_wall_ms + (request_bytes + response_bytes) / 37500`。它表示 300 Mb/s、零额外 RTT 假设下的端到端时延。VO 在两台机器间真实传输的墙钟需要另行测量。四种方法应在同一台机器、相同 CPU 和相同线程数下按同一份查询计划配对。报表先按查询汇总，再对查询等权平均。[计划](../scripts/artifact/run.py) · [报表](../scripts/artifact/report.py)

## 前 512 条正式查询的准备

本轮为测试单独建了两个工作目录。CSR35 上的样本与 LoTTE 在 `/tmp/local/csyhzhou/gem-e2e-readiness.EfHmwYBM`。CSR38 上的两个 MS MARCO 在 `/tmp/local/csyhzhou/gem-e2e-readiness.7TSfitXf`，各自使用 `artifacts/msmarco128` 和 `artifacts/msmarco1024`。两台主机运行的 `first-visit` 完全相同，SHA-256 为 `82c46baa73badec72c2d1cfcad5287ffe55173403558f017c1ff20abc709979b`。研究数据的长期本地备份位置见[材料说明](msmarco-materials.md)。

两个 CSR38 工作目录均已装入前 512 条参考，并保留了前缀以外的冒烟查询 1731，所以各自的 `native-reference.jsonl` 有 513 行。安装后再次审计刚完成的冒烟运行，两个数据集均为 12 / 12。下表链接的本地文件只包含正式计划用到的 512 行。

| CLI 数据集 | 512 条的定义 | 原生对照 |
|---|---|---|
| `lotte` | 冻结计划中的前 512 条，开头是 2100、2283、1941、2930、533 | 已有 2,931 条原生参考，本轮逐条检查了所需的 512 条。[全量原生参考](../results/native/lotte-reference.jsonl.gz) |
| `msmarco128` | 与原始查询 ID 对齐后的行 0–511 | 本轮用原始 FP16 分片和 `gem-reference` 补算 512 条并取回本地。[512 条原生参考](../../outputs/auth-gem-e2e-readiness-834f9f8/msmarco128/native-reference.jsonl) |
| `msmarco1024` | 同一组原始查询 ID，使用 BGE-M3 对应的编码器行和实际 token 数 | 独立计算了此维度的 512 条。前 512 条的查询长度为 3–28，本轮另用行 1731 覆盖了 39 个 token。[512 条原生参考](../../outputs/auth-gem-e2e-readiness-834f9f8/msmarco1024/native-reference.jsonl) |

三个数据集的 1,536 条计划查询均已检查唯一行号、签名快照身份、摘要格式、候选 ID、Top-100 文档的合法范围和排序。每条查询均有 1,024 个候选。两个 MS MARCO 版本的 512 对原始查询 ID 已逐项相等，并与本地精确 Top-400 GT 的查询行和编码器行对齐。每条计时记录保存执行摘要。计算 recall 时，先核对该摘要与同一查询的原生参考一致，再取参考中的有序 `ranking`，按数据集与查询行关联精确 GT。认证时延正式计划是每个数据集 2,048 个完整请求，三个数据集共 6,144 个。

在已准备的 Linux 工作区中执行以下命令即可启动一个数据集的正式计时。示例选用 LoTTE 的 16 个 CPU。两个 MS MARCO 计划各配 32 个线程，应按主机实际分配选择相应的 32 个 CPU。运行时输出确切的结果目录。后续 `report` 可用 `--run` 指定该目录，避免同一数据集有多次实验时选错记录。

```bash
dataset=lotte
py=artifacts/acceptance/venv/bin/python
taskset -c 0-15 bash scripts/isolated.sh "$py" scripts/artifact.py benchmark --dataset "$dataset" --plan unified-prefix512
```

换到一份只有三条 MS MARCO 冒烟参考的发布副本时，可先运行 `scripts/artifact.py reference --dataset msmarco128 --plan unified-prefix512`，1024 维使用相应的数据集名。参考生成器会保留已有的逐查询缓存。正式运行把自己使用的参考冻结在 `records/native-reference.jsonl`，后来增加查询参考后仍可复核原运行。
