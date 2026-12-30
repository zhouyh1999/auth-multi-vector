# GEM 认证集成版使用与验收

2026-12-30　工作树 `auth-gem-v2`　R4 基于已发布的 R3 `b960d46`。详见 [R4 正确性审查与回归](GEM认证R4正确性审查与回归.md)。

本版落实[代码实现任务书](GEM认证代码实现任务书.md)，对应工作区的[最终理论稿](../../GEM_多向量检索认证最终方案_纯理论版.md)和[原核查报告](../../outputs/GEM_认证实现核查_20261228/实现核查与系统测试建议.md)。正式命令为 **`gem-integrated`**。原有八种 ADS 和多种载体仍可供基线研究使用。本文中的通过结论仅限所列测试。

## 一　最短运行路径

在 `auth-gem-v2` 根目录执行。仓库默认使用随附的离线依赖。本次 Windows 本机的 1.91.0 缺少可用 manifest，实际采用已安装的 Rust 1.91.1。未改仓库固定工具链。命令行计划中的相对路径均相对于运行目录。输出使用全新路径，重复试验时保留已发布快照，仅修改 run 计划的 report 路径。若要重新发布，另取 snapshot 和 pins 路径。

~~~powershell
cargo +1.91.1 run --release --offline --locked -p gem-v2-e2e --bin gem-integrated -- publish docs/plans/publish.json
cargo +1.91.1 run --release --offline --locked -p gem-v2-e2e --bin gem-integrated -- run docs/plans/run.json
python tools/summarize_integrated.py target/gem-integrated-r4-results.jsonl target/gem-integrated-r4-summary.json
~~~

[发布计划](plans/publish.json) 的 controls 为 true，故一次准备四组布局。[运行计划](plans/run.json) 对随包索引的唯一请求做两次重复，首访、缓存分开，共 16 次。原始有序 Top-3 应为 1、2、0。前两篇精排同分，按原文档号排序。汇总脚本仅依赖 Python 标准库。

### 更复杂的合成回归

下面的可复现数据有 64 篇文档、24 条不同查询、8 个簇、7 个非空入口位置和 6 个不同入口。6 篇不可达文档分散插在原始号空间中。包含共享文档、重复边、空簇、零查询向量和不等长文档。生成器需要 NumPy，正式 Rust 程序无需 NumPy。

~~~powershell
python tools/make_integrated_fixture.py target/gem-synthetic
cargo +1.91.1 run --release --locked --offline -p gem-v2-e2e --bin gem-integrated -- publish target/gem-synthetic/publish.json
cargo +1.91.1 run --release --locked --offline -p gem-v2-e2e --bin gem-integrated -- run target/gem-synthetic/run.json
python tools/summarize_integrated.py target/gem-synthetic/requests.jsonl target/gem-synthetic/summary.json
~~~

## 二　按功能定位代码

| 功能 | 文件及主接口 | 契约 |
|---|---|---|
| 固定检索规则 | [engine.rs](../crates/gem-search/src/v3/engine.rs) 与 [fixed.rs](../crates/gem-search/src/v3/fixed.rs) | 共享原有确定性状态机。粗表选簇、去重入口轮询、全局 visited、共享堆、严格阈值、候选有序截取 |
| 有向可达与身份 | [reachable.rs](../crates/gem-ads/src/reachable.rs) 的 ReachableGraph、with_leaf_orders | 去重真实入口多源遍历。原 ID 升序压紧可达集合。原始有向邻接顺序和重复项保留 |
| 语义和建树 | [layout.rs](../crates/gem-ads/src/layout.rs) 的 build_layout、inspect_cluster | 全局可达文档 IDF、逐簇真实出边、PPR、固定通量、定容量递归。可单簇取中间概率和割权 |
| 叶位、成员与传输 | [payload.rs](../crates/gem-ads/src/payload.rs)、[hash.rs](../crates/gem-ads/src/hash.rs) | 列表按槽位承诺。服务端按文档查簇，验证端用成员并集和逐簇列表，选证扫描建立命中文档的反向槽位。S/W/R 仍为升序集合 |
| 图证明 | [schemes.rs](../crates/gem-ads/src/schemes.rs)、[fold.rs](../crates/gem-ads/src/fold.rs)、[mht.rs](../crates/gem-ads/src/mht.rs) | Proj-Fold 自身、组覆盖、多副本、已知子树折叠、簇树和顶层验根，记录收费分叉及固定开叶对照 |
| 联合码本 Block | [codebook.rs](../crates/gem-v2-e2e/src/codebook.rs) | 粗码字在前、细码字在后。统一分块，允许跨边界。同一份内积表证明通过后按清单拆表 |
| 精排 Block 与 MaxSim | [block_proto.rs](../crates/gem-quantized-maxsim/src/block_proto.rs)、[carrier.rs](../crates/gem-quantized-maxsim/src/carrier.rs)、[simd.rs](../crates/gem-quantized-maxsim/src/simd.rs) | 逐文档组块，全部候选聚合。Q0 真实行的有符号最大值和整数和。核对服务端返回的原始 ID 与整数分数 |
| 公共证明内核 | [gem-matrix-proof](../crates/gem-matrix-proof/src) | 复用原有承诺、投影、IPA、聚合验证和表一致性检查 |
| 签名与请求绑定 | [manifest.rs](../crates/gem-v2-e2e/src/manifest.rs) | Ed25519 清单、目标摘要、完整请求摘要、构建配置摘要、全量标志和可选归档摘要 |
| 发布与恢复 | [publication.rs](../crates/gem-v2-e2e/src/publication.rs) | publish 按批真实承诺，Publication::open 按可信 pin 恢复，audit 可逐记录检查，按候选从文件读取证明材料 |
| 端到端编排 | [protocol.rs](../crates/gem-v2-e2e/src/protocol.rs) | V2BuildConfig::integrated、V2QueryConfig::integrated、V2Server::serve_query、V2Client::verify_integrated |
| 输入、比较、执行 | [input.rs](../crates/gem-v2-e2e/src/bin/gem-integrated/input.rs)、[check.rs](../crates/gem-v2-e2e/src/bin/gem-integrated/check.rs)、[main.rs](../crates/gem-v2-e2e/src/bin/gem-integrated/main.rs) | 导入两类索引帧及原始分片，真实编解码，三方差分，逐请求 JSONL |
| 固定数据与分析 | [合成生成器](../tools/make_integrated_fixture.py)、[配对汇总](../tools/summarize_integrated.py) | 固定随机种子、失败和完整性检查、按查询等权、配对差值及分位数 |
| 测试 | [图层](../crates/gem-ads/src/tests.rs)、[集成测试](../crates/gem-v2-e2e/tests/integrated.rs)、[文件格式与命令行](../crates/gem-v2-e2e/tests/runner.rs) | 独立叶序、理论算例、顺序、冷暖、损坏拒绝、新查询和原始 ID 导入 |
| 历史对照 | [旧 gem-v2](../crates/e2e-benchmark/v2_main.rs)、[全局排序](../crates/gem-ads/src/partition.rs) | 仅维护发现候选时与具体 ADS 一致。原 gem-v2 bench 仍按查询并集使用稀疏承诺，正式验证器拒绝其清单 |

## 三　理论到代码的实现约定

### 3.1　身份、叶序与 PPR

检索号只来自原始 ID 保序压紧。原 ID 是外部文档身份，逻辑号用于重放和图材料，每个簇内另有从零开始的叶槽。相同两个文档可在两个簇内相对顺序相反。旧全局 order-file 在 Proj-Fold 和 Proj-Direct-Fold 中仅提供叶排序优先级，其余历史对照保留原物理重编号。对原始 ID 的轨迹要求适用于正式集成入口。

保留全局可达但本簇入口无法直接到达的成员。只有建模去除自环和重复方向。存储和认证沿用实际有向邻接行。新的叶列表先编码长度，再按每 ID 至少一位、足够表示最大可达号的固定位宽低位在前打包。逐簇对齐字节，非零补位、重复、截断、越界拒绝。顺序也参与哈希。

离线使用可达文档去重细码统计 df。每条本簇真实方向的权重是 ε 加 IDF-Jaccard，ε 为 max(0.001,1/max(1,K+))。归一化得到 P，悬挂行保持零。r 是均匀背景与本簇 EP 点质量的混合。每轮用 (α+(1−α)π(Z))r+(1−α)πP 更新。默认相邻两轮 L1 差不超过 1e−13，最多 4096 轮，失败显式报错。入口偏置用 λ，均匀重启取 λ=0。发布计划中的 α=1/3、λ=1/2 取自算例，尚未用真实数据调参。

每簇仅求一次 π。将 πᵤPᵤᵥ 与反向通量相加，无重启边。每刀使用全簇冻结权重的诱导子图，真实叶左对齐。例如 6 叶首刀为 4+2。空簇保留簇头，局部空树取 NIL。单叶和无边子图直接按 ID 落位。默认 Exact 采用分支定界，按固定容量求每刀最小割权，等权按 ID 字典序消解。若显式选择 Hybrid，仅在超过 32 个真实成员时采用带等容量交换的近似解。W09 对照在同一切分器上使用未归一化的双向语义权之和。无外部 METIS 依赖，未要求复刻历史切分器的每一棵树。

### 3.2　证明及接受条件

- 线协议升级至 **4**。项目名和 Rust 类型仍保留 v2。旧序列化清单、VO 与新版不兼容，旧实验数据留作历史对照。
- 整体入口数组的摘要和图根共同签在同一清单中。首访内联入口及整本块承诺，缓存初始化单独核验两者。簇头同时绑定簇号、入口、完整有序列表摘要和簇内根。顶层与簇内节点的哈希域分离。客户端在共享入口归并前逐簇检查成员资格。
- 请求绑定包含清单摘要、query_id、维度、token 数、原始查询坐标和 k、rerank_k、cluster_top_t、ef_search。联合码本和非空精排 Block 都使用这一上下文。精排自身还绑定候选原始 ID、长度、承诺和表。不得仅拿 VO 中自报的公钥或版本作为信任依据。
- 图层以 S、W、R 做覆盖，精排发送顺序和验证期望顺序取 trace.candidates。原始 FP16 展开及查询坐标按 floor(32767x) 定点化。正式路径检查范围与 i32 内积。每个真实查询行取带符号最大值，用 i64 求和，以原文档号消解并列，最终展示再缩放。空候选不附精排投影，结果必须为空。
- 客户端先验签、验入口和码本，暂用已解析图材料重放，按重放候选核对精排并恢复摘要，再完成图根与覆盖检查。仅全部通过后交付结果。重放覆盖指定 GEM 过程，不提供全库精确 Top-k 保证。
- 原生参考复用项目原始固定检索状态机，在原始索引上使用串行内积与实际 FP16 文档独立重算。核对队列入口、比较及分数、成员检查、过滤、展开、提前停止、保留堆、候选、完整精排与 Top-k。该差分能检出身份、材料和数据路径差异，共享状态机自身的错误还需检索库的独立夹具约束。

## 四　发布、恢复和系统测试配置

### 4.1　离线

| 计划字段 | 用途 |
|---|---|
| source | 指向随包样本结构目录，或带 inputs 子目录的正式索引根。发布阶段不读 queries.npy、query-rows 或预先候选 |
| snapshot、pins | 前者是新的服务端目录，后者保存每组布局的所有者公钥和签名清单摘要。生产环境须独立可信分发 pins |
| owner_key | 可选的所有者侧 32 字节私钥文件。未提供时从系统随机源生成一次性签名密钥，仅返回公开 pin。复用所有者身份时显式指定并独立保管 |
| threads | 真实 Rayon 工作线程数，必须大于零 |
| build.codebook_height、build.document_height | 联合码本块高和候选文档块高分别指定，默认均为 8。要求维度和高度满足当前投影内核二次幂约束 |
| build.alpha、build.lambda | 正式 EP 重启两个参数均在开区间 (0,1) 内。只在 uniform 对照将 λ 置零 |
| build.cut_policy | 默认 Exact。最坏时间为指数级。Hybrid 供显式选择的大块近似实验使用。构建配置受签名约束，混用两种策略的配对报告会被拒绝 |
| build.batch_size、build.controls | 每批提交的真实文档数，默认 256。controls 默认为 false，只发布 ep。置 true 增加 docid、w09、uniform |

快照包含以下文件。签名私钥不进入快照。

- index.bin 保存原始搜索索引。documents.bin 顺序保存原始 FP16 文档与已量化的证明材料。每篇文档均生成真实承诺，图 ADS 的成员仅取全局可达域。
- catalog.bin 记录原始索引哈希及每篇文档的结束偏移、内容摘要、精排摘要。它的摘要受签名约束。四布局仅写一份文档库。
- ep.bin 等文件保存相应配置和签名清单。打开时校验 pin、目录摘要、原始索引、文档库长度，重新构建布局、ADS 和码本，逐字段核对清单。无需私钥或重做全部文档承诺。默认在读取候选时校验相应记录，audit_all 为 true 时额外全扫。
- 快照保留用于原生差分的真实向量和证明材料，仅供持有数据的服务端或实验机使用。客户端只需要可信 pin、请求和首访材料或缓存。恢复仍需内存容纳完整图及 ADS，尚未在百万级语料上验证资源占用。

### 4.2　正式输入与查询

1. 标准索引根需要 inputs/runner.json、inputs/token-offsets.u64、runner 声明的真实 FP16 分片。msmarco128 和 msmarco1024 读取 inputs/index.v3 的 GEMIDXV3 schema 2 帧。其余读取 imported/index.offline 的 G3OFFLN1 帧。必须提前具备相匹配的原始索引与分片。单独的历史 VO、轨迹或 offline.compact 不能替代这些输入。
2. run 的 queries 可为独立 QueryV3 JSON 数组，或样本和正式根目录。定长矩阵读取 32 token 的 FP32 queries.npy，从 runner 声明的文件或 query-ids.json、query_ids.json 读取原始 ID。也可提供 id_map 文件，包含按矩阵行顺序排列的数字 ID 数组。变长 msmarco1024 使用 FP16 queries.npy、query-offsets.npy 和 query-rows.json 中的原始 ID、行号与真实长度。ID 类型为 u64，不允许重复。指定独立 JSON 时每条需包含 query_id、dimension、token_count、行主序 coordinates 及 params。
3. ids 选择原始 ID，省略即按原始 ID 升序运行全部。expected_count 检查选定条数。params 统一覆盖检索参数，独立 JSON 省略覆盖时沿用逐条参数。repeat 对每一条分别做首访和缓存。layouts 默认遍历 pins 中所有名称，也可仅指定部分。report 为新的 JSONL 文件。发生请求级错误时记录原因并在末尾以失败码退出。
4. 四库实际测试先核对来源清单和授权输入版本，按原始 ID 冻结请求。预期 BGE-M3 1M 为 254，ColBERT 1M 为 32，LoTTE 为 2931，MS MARCO 8M 为 136。BGE-M3 matched16 是 16 条配对子集，独立报告。签名约束本次发布内容，源文件在发布以前是否同一版本仍由所有者核查。没有在这些库上重新生成正式结果。

## 五　计量及验收结果

### 5.1　逐请求口径

`result.trace_orig` 和 `ranked_integer_orig` 使用原文档 ID。`top_k` 每项依次为逻辑号、原文档号、缩放后分数。每一请求都做真实序列化和反序列化。完整 wire_bytes 五段相加等于 vo_bytes。码本和精排各自的 total_wire_bytes 都包含枚举标签和序列化框架，material_bytes 单列主体材料。graph.total_bytes 是内部 ADS 负载，外层 Vec 的长度前缀计在 wire_bytes.graph。首访材料和缓存材料分开，bootstrap_bytes 为单独初始化包的大小，不能再次叠加进内联首访。

Proj-Fold 的实际 H 同时核对两种计数。第一种加总顶层、兄弟、空闲根、邻居组和自身尾摘要。第二种取顶层加隐藏根加分层收费分叉。raw_cover 保存位图规范化前的开叶。unfolded_h 对这组开叶计算式（23）并加上实际顶层摘要。padding_credit 为纯补空兄弟的抵扣，known_credit 为已知子树带来的其余净抵扣。两者之和为 fold_credit，也等于 unfolded_h 减实发 H。fixed_cover_h 独立使用与叶槽无关的覆盖规则，优先 W 的可用副本或组，再按簇号和逻辑文档号选取。它对相同逻辑开叶重计 H，记录逐查询开叶身份摘要，没有重复发送另一份 VO。

各布局实际请求都会重新选择副本。完整图摘要占 32H 字节，VO 还包括列表、细码、邻接、选择元数据、签名、完整两张表和证明。计时涵盖本地构证、候选按需加载、搜索、图验证、码本与候选认证、重放和编解码，分项嵌套。构证包括诊断计数。没有实测网络、TLS 或并发服务时延。汇总先在 query 内平均重复，再给每条 query 同一权重。分位数采用最近秩，配对差值为 ep 减去对应对照。

### 5.2　R4 验收

在仓库根目录用新的输出目录运行以下命令。脚本会重新发布合成数据、核验 192 行原始报告、测试配对拒绝条件、检查旧分块并复算 240 次请求。固定向量与复算范围见 [R4 复审](GEM认证R4正确性审查与回归.md)。无论正式组还是对照组，报告都须核对布局名和实际构建配置。EP 与均匀组必须共用 α、收敛容差和最大迭代数。

~~~powershell
python -B tools/run_r4_review.py target/r4-review --toolchain 1.91.1
~~~

### 5.3　历史记录，仅适用于 R3

| 检查 | 实际结果 |
|---|---|
| T1 复跑原核查程序 | 普通 DocID、manual、swap 全部为候选 [1,0]、Block [1,0]、Top-1 0。同分三组全选 0。独立叶序反向共享、重复有向边与损坏编码测试通过 |
| T2 自动建树 | 第 1 簇平稳质量 [11/36,7/36,23/90,11/45]，第一刀 AB 与 CD、割权 1/8。第 2 簇 EH 与 FG，π(F)=1/24。另测悬挂回流与不收敛拒绝 |
| T3–T4 端到端 | 九文档自动布局展开 [0,4,1]，评分 8 篇，H=5。全负与末块补位、跨粗细边界、空候选、顺序和返回分数篡改均通过预期检查 |
| T5 发布与版本 | 新查询可命中原先未选的文档 8，损坏目录和文档拒绝。稀疏、错快照、错请求、错误缓存材料、证明降级拒绝 |
| T6 文件与命令行 | 用随包样本构造两类索引帧，覆盖固定及变长输入和非连续原始查询号。额外执行随包样本 1 条 × 4 布局 × 2 访问模式 × 2 次 = 16 请求，合成集 24 条 × 4 布局 × 2 访问模式 = 192 请求，均成功 |
| T7 库和集成回归 | gem-search 34、gem-ads 7、gem-matrix-proof 11、gem-quantized-maxsim 6、gem-v2-e2e 库 3、集成 7、命令行 1，共 69 通过，0 失败，1 项项目默认忽略 |

合成集的首访每查询平均 H 依次为 DocID 32.583、W09 33.375、uniform 33.583、ep 33.292。该用例中 EP 偏置相对于均匀重启减少约 0.292 个摘要，相对 DocID 增加约 0.708 个。合成数据只用于正确性和统计链路验收，不据此主张真实库上的性能优势。对照删行、重复、混用快照和失败行，汇总均拒绝。原始记录在[验收目录](../../outputs/GEM_认证集成验收_20261229)。

~~~powershell
cargo +1.91.1 test --release --offline --locked -j 4 --no-fail-fast -p gem-ads -p gem-v2-e2e -p gem-matrix-proof -p gem-quantized-maxsim --tests -- --test-threads=2
cargo +1.91.1 test --release --offline --locked -j 4 -p gem-search --no-default-features --lib -- --test-threads=2
~~~

未执行的是项目默认忽略的大规模串并行 MSM 一致性测试 seeded_serial_and_parallel_arguments_are_identical。未编译 Linux 历史 TLS 基准的全部原生依赖。集成命令是单进程的真实编解码与客户端验收，后续四库正式评测仍需原始完整输入。
