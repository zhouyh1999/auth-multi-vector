# auth-gem 最新代码审查指引

**交给审查者的任务**　请独立审查四种现行 GEM 多向量认证方法，重点审查两个 Block 布局合并粗、细码本证明后的正确性。沿一次完整查询，从所有者签名追到客户端重算并核对有序结果。报告需要说明客户端接受结果的依据，检查合法查询与材料升级能否完成，并判断同等检索工作量下的时延收益是否成立。每项结论给出代码位置、验证记录和未覆盖项。修复建议写入报告，临时验证放在独立工作副本。

## 一、锁定要审的版本

仓库位于 `C:\Users\csyhzhou\Documents\ChatGPT\multi-vector retrieval\auth-gem`。本文编写时已验收的代码与证据基线是 **`717affe0085f17776435fdbb8b874d7860d60af7`**。所有命令从仓库根运行，文末有报告格式。单独收到此文件时，仍可按文中列出的路径和函数名在仓库定位。

```sh
git rev-parse --show-toplevel
git rev-parse HEAD
git status --short --branch
git log -7 --oneline --decorate
git rev-parse "archive/block-separate-codebooks-v1^{commit}"
git diff --stat archive/block-separate-codebooks-v1..717affe -- crates scripts tools
git diff --name-status 717affe HEAD
```

记录实际审查的完整提交号及工作区差异。编写时这次升级保存在本地 `main`，远端跟踪分支 `origin/main` 仍是 `979d25d`。若在另一台机器接手，先确认那里能够解析 `717affe` 和归档标签。若本地 `main` 又合入了实现变更，把新增差异纳入本次审查，并对受影响路径重新取证。上面最后一条命令比较已提交内容，工作区另有改动时还要看 `git diff` 和 `git diff --cached`。本地另有一份针对 `d3d1a5b` 的未跟踪旧审计文档 `docs/unified-document-tree-audit.md`，其中的发现可作线索，逐项以本次代码为准。

| 历史位置 | 用途 |
|---|---|
| `979d25d` | 逐 token VIDA 服务端优化。检查批量计算的见证向量（witness）和承诺与逐 token 验证是否等价。 |
| `d3d1a5b` → `e20bde8` | 四个统一文档树布局及空入口、倒排材料恢复修复。旧 Block 的最终快照为标签 `archive/block-separate-codebooks-v1`，粗、细、精排块高分别是 8、32、128。 |
| `ac56e5b` → `1e0e2d6` → `717affe` | 统一码本实现、计划中显式记录块高、配对实验及复核工具。性能实验所用 Rust 实现对应 `ac56e5b`。 |

## 二、先分清四种方法和四类请求

| 当前方法 | 编号 | 完整查询怎样认证码本 | 邻居的簇归属从哪里验证 |
|---|---:|---|---|
| `raw_unified` | 10 | 分别打开粗、细码本材料，客户端从定点坐标重算分数 | 文档叶里的归属字段 |
| `vida_per_token_unified` | 11 | 两本分别认证，每本对每个查询 token 验一份 IPA（内积证明） | 文档叶里的归属字段 |
| `block_base` | 15 | 粗细合成一份材料、一张分数表、一份码本投影证明 | 文档叶里的归属字段 |
| `block_postings` | 16 | 与基础 Block 共用码本材料，每次请求生成自己的一份证明 | 入选粗簇的完整文档 ID 名单和共享 Merkle 证明 |

两个 Block 的签名布局版本是 v2，码本块高 8，文档精排块高 128。编号 10、11 仍用其 v1 布局。归档中另一组编号 0、1、2、5 用于历史协议复验。审查的正确性标准是给定签名索引、查询和检索参数后，得到与原生定点 GEM 相同的候选与排序。[方法注册和签名清单](../crates/authentication/src/unified.rs) · [运行计划](../scripts/artifact/run.py)

| 请求范围 | 审查时应看到的行为 |
|---|---|
| `coarse`、`fine` | 各自返回目标阶段的认证结果。对 Block，这两种独立诊断都会验证整份统一码本，然后取所需的一段。 |
| `rerank` | 请求给出有序、去重、范围合法的非空候选。核验候选文档的材料、真实 token 数和精排，码本证明数为零。 |
| `all` | 请求只给查询。客户端用认证后的分数选簇，验证入口、图和剪枝，重放得到候选，再验证文档精排与有序结果。正常非空的 Block 查询有一码本证明和一精排证明。 |
| `all` 且入选簇都无入口 | 客户端仍验证码本与入口。倒排版还验证入选簇的空名单。重放后应接受零候选、零结果，且无需精排证明。 |

## 三、沿一条完整查询读代码

从 [正式运行入口](../crates/e2e-benchmark/serve_main.rs) 的 `service.measure_visit` 开始，确认 10、11、15、16 会分派到 `measure_unified`。审查重点在下表。建议选一条样本 `block_postings/all` 走完整条路径，再用同一查询对照 `block_base/all`。记录每个关键值是谁产生的、客户端用什么已认证的值核对它。

| 环节 | 从哪里读 | 要回答的问题 |
|---|---|---|
| 所有者制备和发布 | [bundle_owner.rs](../crates/e2e-benchmark/bundle_owner.rs)、[prepare_unified](../crates/authentication/src/unified.rs#L143)、[publish_joined_codebook](../crates/authentication/src/joint_codebook.rs#L38) | 谁验证源快照和原码本？新材料与原定点坐标、文档字段和所有者之间怎样对应？哪些根和参数被签入布局清单？ |
| 首次取得信任材料 | [first_visit.rs](../crates/authentication/src/first_visit.rs)、[UnifiedRelease::check](../crates/authentication/src/unified.rs#L82) | 从本地信任锚到源快照、材料签名、布局版本、方法、块高、文档根和可选倒排根，检查链条能否闭合。TLS 来源身份、所有者签名和实验回执各自保证什么？记录实验密钥的信任假设。 |
| 请求与服务端出证 | [Query::check](../crates/authentication/src/unified_query.rs#L30)、[prove_books](../crates/authentication/src/unified_query.rs#L327)、[unified_server](../crates/authentication/src/unified_query.rs#L372) | 方法、范围、查询参数、候选输入和清单摘要如何绑定？服务端用哪张表选簇、哪些文档参与打分、实际发了哪些字段？ |
| 客户端验包和重放 | [receive](../crates/authentication/src/unified_query.rs#L525)、[Documents::verify](../crates/authentication/src/unified_query.rs#L76)、[定点检索与精排](../crates/gem-search/src/v3/fixed.rs) | 只给请求、已核验的发布材料和 VO（验证对象），客户端怎样重建候选、距离和结果顺序？定位最终排序的比较点，确认 `receive` 返回执行摘要和行数，随后才由计量入口核对原生参考。 |
| 准备、计量与审计 | [材料准备和升级](../scripts/artifact/data.py)、[measure_unified](../crates/authentication/src/unified_query.rs#L683)、[逐请求审计](../scripts/artifact/audit.py) | 哪些工作发生在首次查询中，哪些发生在离线准备或计时结束后？每条记录能否对应同一次查询、同一份签名发布和一条 TLS 回执？ |

### 1. 统一码本和 Block 算术

- **先看数据的形状。** 按源快照签名的行数，粗码字在前、细码字在后，拼完再按 8 行分块，只给最后一块补零。随包样本有 10 行粗码字、35 行细码字，共 6 块。第 2 块应含 2 行粗码字和 6 行细码字，最后一块有 5 行真实码字。对每个查询 token，客户端都应切出 10 个粗分数和 35 个细分数。用这个例子检查跨块边界、第二个 token 的起始位置和补零行的处理。[材料构造与逐 token 切表](../crates/authentication/src/joint_codebook.rs) · [样本说明](../dataset/sample/README.md)
- **追一份真实证明。** 比对 `Query::codebook_statement`、`Book::verify` 与 `verify_arithmetic`。核对统一码本使用自己的证明阶段 `ProjectionStageV1::Codebook`，证明绑定这次查询、布局、块高、材料和分数表。投影 IPA 与聚合等式都要走到客户端验证。签名清单中的两个逻辑码本位置可以写同一根，仍需从序列化的 VO 确认只包含一份材料及一份证明。[请求与证明](../crates/authentication/src/unified_query.rs) · [算术验证](../crates/authentication/src/e2e.rs#L625) · [投影与聚合等式](../crates/gem-matrix-proof/src/lib.rs)
- **核对两层边界。** 码本块高作用于码字行，精排块高作用于每篇候选文档的真实 token。检查维数和表长的乘法、总行数的加法、文档尾块和定点负值。已有大于 65,535 行的测试覆盖切表辅助函数，在报告里写明实际验证到了哪一层。[切表测试](../crates/authentication/src/joint_codebook.rs#L161) · [表的序列化顺序](../crates/authentication/src/compact_protocol.rs)

### 2. 文档树、簇名单与检索重放

- 对照两种 Block 的 `document_leaf`、`used_docs` 和 `Documents::verify`。逐项跟踪文档 ID、真实 token 数、细码、邻接表和精排材料怎样进入叶哈希。客户端应按自身重放得出的访问集合核对已打开的文档、字段和顺序。基础版还需要打开只参与簇归属判断的文档。倒排版通过名单完成这部分判断。[叶定义](../crates/authentication/src/unified.rs#L123) · [披露集合与验证](../crates/authentication/src/unified_query.rs) · [Merkle 多叶验证](../crates/gem-auth-v3/src/merkle.rs)
- 对 16 号方法，先定位客户端从已认证粗分数算出的入选簇，再跟到 `ClusterProof::verify`。检查簇目录签名、名单树根、簇 ID 与完整编码名单的绑定、多个入选簇的共享路径，以及每个非空入口确实位于**它自己的簇**。最后确认邻居剪枝使用的是已验证名单的并集。分别看空簇、多个簇重叠和只因归属而访问的邻居。[名单构建、编码与验证](../crates/authentication/src/cluster_postings.rs) · [完整查询重放](../crates/authentication/src/unified_query.rs#L525)
- 用样本期望值检查有序结果。候选是 `[0,1,2,3]`，前三名是 `[1,2,0]`，文档 1 和 2 的距离相同。核对距离值、同分次序和最长文档 129 个 token 的尾块。再跑“入选簇都无入口”的现有集成测试，区分完整查询的合法空结果和独立精排的非空候选契约。[样本期望](../dataset/sample/expected.json) · [空入口与材料恢复测试](../scripts/tests/test_preparation.py)

### 3. Raw、VIDA、历史兼容与恢复

- **Raw。** 从已认证码本坐标和文档材料追到客户端重算，核对定点表示、维数、真实行数。与同一查询的原生阶段摘要及最终排名对照。**VIDA。** 沿 `vida_plans`、`vida_per_token_witnesses`、`vida_verify_proofs` 确认每个 token 有自己的挑战和证明，批量计算 witness 后仍验证同一个声明。用现有标量对照测试检查分组尾部。32-token 样本每个非空认证阶段应有 32 份 IPA。[Raw 与 VIDA 验证分支](../crates/authentication/src/e2e.rs) · [VIDA 优化和标量对照](../crates/authentication/src/vida_baselines.rs)
- **请求声明。** 旧审计指出，正常客户端写入 `FixedRawFp16`，而请求里还有一个 `backend` 字段。请同时阅读正式客户端构造、`Query::check` 和通用请求校验，说明该字段由谁约束，对支持的输入、执行算术和结果接受各有什么影响。对这种接口语义问题，应给出与影响相称的定级。[统一请求](../crates/authentication/src/unified_query.rs) · [通用请求验证](../crates/gem-auth-scheme-v3/src/protocol.rs#L26)
- **输入与错误处理。** 从线上字节解码追到对象验证，核对长度上限、尾随数据、字段数量、ID 范围、有序性及真实行数。区分编码器能解析、协议允许、应用最终接受这三步。对边界输入，查看分配和索引前的检查及错误返回路径，再用已有样本回归确认失败发生在哪一层。[字节解码](../crates/authentication/src/e2e.rs#L84) · [VO 的形状和覆盖检查](../crates/authentication/src/unified_query.rs#L525)
- **升级和恢复。** 从正常 `prepare`、`benchmark` 入口分别追到 `has_layout_catalog`、`publish_bundles` 和发布校验。用现有测试核对旧目录升级、统一码本缺失或截断、簇目录或名单缺失、完成标记与分片不符。区分从已认证输入重建成功和因源材料失效而拒绝。检查进程中断或重试后文件名、内容根、签名及对外发布是否仍对应同一版本，并核对 CLI 加锁与单文件原子写入各自的范围。[准备流程](../scripts/artifact/data.py) · [CLI 锁和分派](../scripts/artifact.py) · [发布前校验](../crates/authentication/src/first_visit.rs#L99)
- **v1/v2 兼容界面。** 核对旧客户端配旧发布、当前客户端配当前发布的正常样本，以及两个布局分别替换版本后的既有拒绝记录。区分“取回旧版本验证历史 VO”“从旧材料重新发布 v2”和“按旧计划复核已有记录”。关注 Raw、VIDA 的发布字节，以及同名 Block 升级前后的文档根和适用的簇倒排根。[布局验证](../crates/authentication/src/unified.rs) · [正式接收函数的样本回归](../crates/authentication/src/unified_regression.rs)

## 四、复验顺序与命令

### A. 先核对已有证据（Windows 或 Linux）

在含 Git 历史的仓库根目录运行，使用 Python 3.10 或更高版本及 Git。复算这一步只读取仓库自带文件，无需 149 GB 的 LoTTE 输入。解释器在 Linux 上若名为 `python3`，替换下列 `python` 即可。

```sh
python tools/check_package.py
python tools/verify_block_codebook_upgrade.py docs/evidence/block-codebook-v2.zip
```

第一条检查登记文件的 SHA-256。第二条从压缩包重算统计，并核对被冻结的查询、源码身份、原生结果摘要、签名发布摘要及 TLS 回执。将输出与 [已发布汇总](evidence/block-codebook-v2.json) 对照。包中 `old/records/`、`new/records/` 是逐查询记录，`checks/cross-layouts.json` 是两个布局的八项跨版本检查，`runner/instrument.py` 和 `runner/tcp.rs` 是本轮 TCP 实测所用的适配器。该步骤在审查报告中标为“归档复核”。[复核脚本](../tools/verify_block_codebook_upgrade.py) · [原始证据包](evidence/block-codebook-v2.zip)

### B. 在独立 Linux 副本跑当前源码和样本

从拥有待审提交的 Linux x86-64 仓库运行以下 Bash 命令。沿用项目的 Rust 1.91.0、Python 3.10、C/C++ 工具链、Bubblewrap 和 iproute 环境。独立工作树让新生成的 `docs/evidence` 构建日志、样本材料和回执与原归档分开。下例使用新的目录名，已有审查副本时可直接进入该副本。

```bash
set -euo pipefail
review_commit=$(git rev-parse HEAD)
review_tree="../auth-gem-review-$(git rev-parse --short HEAD)"
git worktree add --detach "$review_tree" "$review_commit"
cd "$review_tree"
export PYTHON_BIN="$(command -v python3.10)"
bash scripts/isolated.sh bash scripts/acceptance.sh all
```

`all` 会离线构建 release、运行 Rust 和 Python 默认测试、制备样本、计算参考、执行四方法 × 四范围的 16 次请求，并检查冻结夹具。保存该次 stdout、退出码和本次打印出的 `results/sample/unified-sample-…` 目录。查看其中 `audit.json`、`rejections.json` 和 `records/q0000.jsonl`。基线的 16 次请求对应 16 条回执，编号 10、11、15、16 的定向拒绝项分别是 **13、14、23、25**。对两个 Block 检查粗分数、细分数、缺少或重复的码本证明、证明阶段和清单版本，对 16 再看名单覆盖。逐项标明是被哪层检查拒绝。[验收脚本](../scripts/acceptance.sh) · [拒绝用例名称和实现](../crates/authentication/src/unified_regression.rs)

需要单独定位问题时，可在已构建的审查工作树运行下面的定向回归。前两条分别检查逐 token 切表、VIDA 见证向量和标量参考的一致性。最后一条覆盖空入口，以及两次从零准备、材料缺失或损坏后的恢复。

```bash
bash scripts/isolated.sh cargo test --locked --offline -p gem-auth-scheme-block-multi-bench partitions_each_token_at_the_signed_boundary
bash scripts/isolated.sh cargo test --locked --offline -p gem-auth-scheme-block-multi-bench per_token_witness_matches_field_sum_across_group_and_tile_tails
bash scripts/isolated.sh artifacts/acceptance/venv/bin/python -m unittest -v scripts.tests.test_preparation
```

基线的 Rust 默认测试通过 142 项，4 项标为忽略，其中 3 项另以 release 运行通过。剩余的历史 Raw 10k 需要其专用旧快照。Python 集成测试通过 6 项。新报告请列本次实际执行数，并确认定向筛选命中了具名测试。[测试清单和扩展用例](tests.md)

### C. 有完整 LoTTE 输入时做真实查询复验

使用审查工作树自己的 `artifacts/lotte`。首次导入 900 个输入文件的步骤见项目 README。以下命令用于已导入数据的工作树。`test-e2e` 会准备本副本的发布材料。`unified-smoke` 在真实索引上对查询 0、2857 执行四方法 × 四范围，共 32 次。命令从本次日志取回运行目录，防止误核同机上的旧实验。

```bash
set -euo pipefail
py=artifacts/acceptance/venv/bin/python
smoke_log=$(mktemp)
bash scripts/isolated.sh "$py" scripts/artifact.py validate-data --dataset lotte
bash scripts/isolated.sh "$py" scripts/artifact.py test-e2e --dataset lotte --plan unified-smoke | tee "$smoke_log"
smoke_run=$(awk -v p="$(pwd -P)/results/lotte/unified-smoke-" 'index($0,p)==1 { print; exit }' "$smoke_log")
test -f "$smoke_run/audit.json"
bash scripts/isolated.sh "$py" tools/check_native.py results/native/lotte-reference.jsonl.gz "$smoke_run"
```

若复验当前四方法的前 512 条，使用 `bash scripts/isolated.sh "$py" scripts/artifact.py benchmark --dataset lotte --plan unified-prefix512`。它产生当前四方法各 512 条完整请求。已归档的 **Block 升级对照**则是旧基础、新基础、旧倒排、新倒排各 512 条。两组实验恰好都有 2,048 次请求，回答的问题不同。需要重测升级收益时，按证据包中的同机交错顺序、两版签名材料和相同 TCP 计时方式运行，记录本次环境。只有小样本或归档可用时，照常完成源码审查并标注实跑覆盖范围。[LoTTE 运行说明](../README.md) · [独立原生结果核对](../tools/check_native.py)

## 五、怎样判断性能结论

下面是基线归档数据，供对账。每个布局都用自己的 v1 与 v2 比，条件为 LoTTE 128 维、冻结顺序前 512 条、CSR35 同机 16 线程、300 Mb/s 限速 TCP 回环、零额外 RTT。每种组合对每个查询各执行一次。

| 布局 | v1 平均完整时延 | v2 平均完整时延 | v2 更快的查询 | 每条 VO 的变化 |
|---|---:|---:|---:|---:|
| 基础 Block | 1,557.6 ms | 1,497.6 ms | 493 / 512 | +93,259 B |
| 簇倒排 Block | 1,415.2 ms | 1,353.8 ms | 503 / 512 | +93,259 B |

1. **先核对工作量。** 对同一 query、同一布局的 v1/v2 逐条比较索引摘要、检索轨迹与结果摘要、候选数、打开文档数、精排真实 token 行数及返回排名。此批每条有 1,024 个候选、100 条结果。当前完整请求的顶层 `candidate_count` 记录显式传入的候选数，实际候选数看 `server_phases.candidates`。
2. **再核对证明和字节。** 检查 `server_phases.codebook_openings` 和 `codebook_projections`，完整 v2 两项均为 1。LoTTE 合并后有 36,864 个码字，32 个查询 token 的码本分数共 4,718,592 字节，精排表另外计算。核对 `wire_parts` 之和等于 `response_bytes`。细码本由 32 行块改为 8 行块，承诺增加 98,304 字节，扣除少发的一份投影、IPA 和编码，净增 93,259 字节。
3. **最后看计时。** 常规 runner 用 `modeled_e2e_ms`，传输项按字节数折算。本次配对归档的 `measured_e2e_ms` 含实际 TCP 收发。区分两种口径，按 query 配对计算均值差、胜数和区间，检查服务端与客户端分项。单独跑的粗、细诊断各有一次首次访问与完整码本证明，完整查询成本直接取 `all`。核对剔除 8 条选块高校准查询后结论是否一致。[方法、块高选择与耗时分解](block-codebook-v2.md)

## 六、审查报告怎样交付

建议按下列顺序写，方便维护者直接定位和决定修复优先级。

1. **结论和范围。** 写明完整提交号、审查的四种方法和请求范围、当前是否发现影响结果正确性或可用性的问题。列出结论依赖的信任假设。原生参考和客户端共享部分定点算术及重放代码，要写明哪些结果又经过独立样本期望值检查。
2. **按影响排序的发现。** 每项给出「受影响方法和请求｜代码路径、函数及行号｜成立条件｜预期与实际行为｜证据｜最小修复建议及回归测试」。区分错误结果被接受、合法查询失败、发布或恢复失败、测量口径偏差、接口规范问题。静态判断注明推理依据，已有实测附命令、退出码和记录位置。
3. **验证记录和缺口。** 每项标注“本次实跑”“归档复核”“静态阅读”或“未覆盖”。列出诚实样本、有代表性的边界、旧材料升级、两个布局的版本交叉检查、实际跑过的真实查询。给出复验目录或可定位的证据文件。即使未发现需要修复的问题，也要列明缺少的输入、未跑的用例及其影响。
