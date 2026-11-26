# 四种 GEM 认证方法修复后独立复审

2026-11-26。**已通过的查询没有出现错误候选或错误排序。上轮四个具体问题的回归通过，但发布、缓存复用和备份恢复仍有四处可用性问题，其中两处为 P2。** 最应优先修复的是 MS MARCO 的首次封存。一套无法启动查询的材料现在仍能得到通过验证的发布清单。

本次按交接文档启动了一名新的独立审查者。审查者与主审查各自使用私有数据副本，未修改业务实现。实际版本为本地 `main` 的 `7c69c6faa05a21beb1ea96409166281caf35c314`，包含 18 个已有未提交修改。CSR35 从空构建目录编译前，逐项对齐了 149 个源码、配置和相关登记文件。文件清单 SHA-256 为 `79c9a74458c9d7f1f3ea05ddca9da961d3e6c0c50f9621075375e2830830e1c7`。证据包中的 `identity.json`、`source.sha256` 和 `reviewed.patch` 可定位本次快照。[审查要求](code-review-handoff.md) · [本轮证据包](evidence/code-review-postfix-7c69c6f.zip)

## 需要修复的问题

| 优先级 | 成立条件与实际影响 | 与前一版的关系 |
|---|---|---|
| P2 | MS MARCO 的离线快照或已签名文档树在首次封存前只复制了一部分，封存和校验都能通过，随后启动或发布失败 | 完整性修复覆盖了 VIDA 行和全局签名，另外两类材料仍有缺口 |
| P2 | 恢复一套内部一致、所有者相同但属于另一份索引快照的完整缓存后，数据集级缓存复用能替换正常发布，随后查询启动失败 | 上一轮已存在。现行修复验证方法之间来自同一源，数据集级入口仍缺少与本地输入的比较 |
| P3 | sample 或 LoTTE 的直接发布入口在历史材料仍在、四个现行方法的清单和 pins 全缺时，可成功撤下现有的 16 个现行发布包 | 相对已提交版本的回归，上一轮工作区已有。本轮新增回归覆盖了仅缺清单的情况 |
| P3 | 已封存的 MS MARCO 备份含普通的 `public/notes/` 时，向没有公开包的目标恢复会失败 | 由辅助目录处理与恢复顺序共同触发。上一轮已验证的原样重发仍然成功 |

### P2　首次封存仍可登记损坏的离线快照或文档树

**本次实跑。** 独立审查者在真实 MS MARCO 128D 副本中分别验证了两个文件，每次只改变一份待封存材料。离线快照原长 1,067,741,145 B，只复制前 533,870,572 B 后，`seal_msmarco` 仍登记 374 项，`validate` 和公开包发布均通过。四法 smoke 在第一条请求前退出 1，报告 `invalid offline reference frame`。恢复完整离线快照后，另将 Block Base 文档树从 67,109,012 B 复制到 33,554,506 B。封存与校验再次通过，直接发布才报告解码到达文件尾。证据见 `independent-reviewer/csr38/checks.log`。

封存时计算的是文件当前的长度和摘要。后续逐项校验只能验证它仍与这次登记相同。运行器已有离线帧、输入绑定和可信快照检查，发布器已有文档树、名单和统一码本的签名根检查；单独封存时调用的 `check-population` 只覆盖其中一部分。建议在首次封存和恢复提交前共享这些语义校验，再写入发布清单。将上述两个案例纳入回归，并验证失败时已有清单保持可用。检查可以留在离线阶段。[封存入口](../scripts/artifact/data.py#L158) · [封存所用 Rust 校验](../crates/authentication/src/first_visit.rs#L184) · [发布前的材料检查](../crates/authentication/src/first_visit.rs#L165) · [运行器载入快照](../crates/e2e-benchmark/serve_main.rs#L122)

### P2　完整旧缓存能覆盖另一份快照的正常发布

**本次实跑。** 在正常样本数据及其公开包旁恢复了另一份完整、可独立发布的同所有者缓存。本地 `inputs/trusted.json` 的源摘要以 `e88eee8a` 开头，缓存四法的源摘要均以 `8a43d4de` 开头。调用正式 benchmark 所用的 `publish_bundles(reuse_catalog=True)` 成功，目标 Raw 公开包摘要从 `79024079…` 变为缓存包的 `f9498eea…`。随后四方法样本 benchmark 在服务加载时报告 `cluster directory snapshot or dimensions`，退出 1。记录见 `logs/csr35/coherent-cache.log`。

直接发布工具接收一套自洽的 bundles 有合理用途。拥有数据集上下文的缓存复用入口应先比较已验证的源与本地可信快照，发现不一致时转到已有的重建流程。回归应覆盖整套旧缓存，而不仅替换一个布局，验证能从当前输入重建或在安装前拒绝。已封存 MS MARCO 的标准 CLI 另有布局与数据集可信源比较，本项实测范围为样本。[缓存复用入口](../scripts/artifact/data.py#L110) · [四方法源一致性检查](../crates/authentication/src/first_visit.rs#L158) · [运行时拒绝位置](../crates/authentication/src/cluster_postings.rs#L52)

### P3　不完整的输入可触发未请求的历史布局切换

**本次实跑。** 一个原有 33 个文件的正常样本发布目录仍在使用。输入副本保留全部历史方法及文档树、统一码本和倒排名单，四个现行方法的清单和 pins 在这一次复制中尚未到位。直接执行 `first-visit publish` 退出 0，公开目录降至 17 个文件，现行四法各自的四个范围全部撤下。补齐输入后重发又恢复为 33 个。该场景适用于 sample 和 LoTTE 一类兼容历史方法的发布入口，MS MARCO 发布时会强制检查现行布局。独立记录见 `independent-reviewer/csr35/partial-source.json`。

程序用输入中是否还有任意一个现行清单或 pins 判断发布模式；安装时，未被新集合枚举的受管文件会被撤下。与已提交版本作静态对照，其逐文件安装逻辑在相同条件下会留下原有的现行发布。建议已有目标含现行方法时要求四法齐备，或让调用者显式选择降级。保留纯历史材料向空目标发布的能力，并断言失败时公开集合与原集合完全相同。[发布模式选择](../crates/authentication/src/first_visit.rs#L150) · [切换时撤下旧方法](../crates/authentication/src/first_visit.rs#L241) · [现有部分复制回归](../scripts/tests/test_preparation.py#L207)

### P3　带辅助目录的合法备份无法恢复到新公开目录

**本次实跑。** 在正常 128D 副本的 `public/notes/README.txt` 放入普通发布说明。相同材料重发成功，正式封存也成功并登记该文件。目标预置匹配的输入和材料，初始没有 `public/` 或 `release-files.json`。恢复函数先复制了说明文件，随后发布器发现目标已有辅助目录，拒绝安装。退出时说明文件已存在，公开包为 0，发布清单尚未落盘。证据见 `logs/csr38/notes-restore.log`。

建议在私有暂存目录组装备份自身声明的辅助文件和已核验的公开包，再整体安装。保持对目标中已有用户文件的保护。回归覆盖原样重发、备份恢复至空目标，以及已有目标含不同注释时的保留行为。[封存递归枚举](../scripts/artifact/data.py#L162) · [恢复文件分派](../scripts/artifact/msmarco.py#L160) · [正式发布时点](../scripts/artifact/msmarco.py#L195) · [辅助目录处理](../crates/authentication/src/first_visit.rs#L258)

## 上轮修复的逐项判定

| 原问题 | 本次结果 | 验证与适用范围 |
|---|---|---|
| 同一所有者签名的不同来源混入一次发布 | 原案例通过 | 真实的两份样本快照覆盖单独换入 Raw 现行包和历史包两种情况。测试核对明确拒绝原因和原公开文件摘要。整套缓存与本地数据集失配见第二项 P2。[混合快照回归](../scripts/tests/test_preparation.py#L18) |
| VIDA 行材料、全局签名缺失或损坏 | 原案例通过 | 真实 128D 副本分别覆盖截断、等长内容变化、缺少全局签名、拿错另一份有效全局签名；直接发布、封存、validate 三个入口共 12 项均拒绝。恢复缺项清单也被拒。修回原字节后检查通过。证据见 `logs/csr38/material-regression.log`。 |
| 后续补参考使原运行失去可审计性 | 修复后新建的运行通过 | 先跑三条查询，再用正式 `gem-reference` 补另一条。原运行两次审计都通过 12/12，报告可重新生成；改动或移除运行内参考会被拒绝。修复前的运行仍依赖与原摘要吻合的共享参考。独立审查者恢复原三条参考后，历史运行通过 12/12。证据见 `logs/csr38/ms128.log`、`independent-reviewer/csr38/legacy-audit.json`。[参考冻结](../crates/e2e-benchmark/serve_main.rs#L178) · [审计选择](../scripts/artifact/audit.py#L38) |
| `public/notes/` 阻止相同内容重发 | 原案例通过 | 样本测试核对公开目录 inode 和注释文件；真实 128D 发布也成功。内容需切换时已有目录受到保护。含注释的备份恢复场景见最后一项 P3。[原样重发回归](../scripts/tests/test_preparation.py#L207) |

更早的五项修复也在本轮源码和默认测试中复核。旧样本的分片完成标记在核对原输入和文件后可以迁移；发布前会校验文档树内部层次及名单；既有测试中的部分输入和失败重试保留此前发布；HTTP 状态行及头字段共享 8,192 B 上限；现行请求统一要求 `FixedRawFp16`。合法空入口完整查询走零候选、零结果分支。前面的两个发布发现说明了现有恢复测试的边界。[标记迁移](../crates/authentication/src/population_owner.rs#L220) · [树校验](../crates/gem-auth-v3/src/merkle.rs#L55) · [有界读取](../crates/authentication/src/first_visit.rs#L318) · [请求约束](../crates/authentication/src/unified_query.rs#L30)

## 客户端怎样确认排序

1. 所有者用源快照中的定点粗细坐标制备码本，校验源文档和材料根，签署方法编号、布局版本、块高、码本根、文档根和适用的倒排根。客户端在首次 TLS 连接中取得发布材料，并从本地信任锚验证签名。实验回执将本次材料获取与计量记录关联。结论依赖本地信任锚、所有者制备、签名、哈希和算术证明的安全假设。[统一制备](../crates/authentication/src/unified.rs#L197) · [原码本与统一码本](../crates/authentication/src/joint_codebook.rs#L38) · [首次信任](../crates/authentication/src/first_visit.rs#L51)
2. Raw 由客户端用认证坐标重算分数；VIDA 对每个查询 token 校验新的挑战和 IPA。两个 Block 布局每份完整响应各有一份统一码本打开和投影证明。客户端验证绑定查询、码本阶段、材料根和分数表的声明，再按签名行数逐 token 切出粗细分数。本轮对样本实际 VO 另用 NumPy 从原坐标复算：10 粗行与 35 细行按高 8 合为 6 块，跨界块含 2 粗行和 6 细行，尾块含 5 行；32 个 token 共 1,440 个码本分数。VIDA 的每个非空阶段有 32 份 IPA。[逐 token 切表与回归](../crates/authentication/src/joint_codebook.rs) · [算术验证](../crates/authentication/src/e2e.rs#L625) · [VIDA 验证](../crates/authentication/src/vida_baselines.rs#L223)
3. 客户端从已验粗分数选择簇，核对每簇入口，随后重放图检索。基础 Block 从已认证文档叶取邻居归属，倒排 Block 从完整编码名单及共享 Merkle 路径验证每个入选簇，再用名单并集剪枝。样本倒排响应包含 5 个入选簇，其中 1 个为空，路径含 3 个共享兄弟节点。重放所得文档和字段集合还需与响应逐项对应。[名单验证](../crates/authentication/src/cluster_postings.rs#L348) · [重放与披露覆盖](../crates/authentication/src/unified_query.rs#L529)
4. 依据候选真实 token 数验证精排材料后，客户端独立排序，并比较完整的有序结果。样本四法得到候选 `[0,1,2,3]`，文档行数依次为 1、2、3、129，前 3 名为 `[1,2,0]`。前两名距离均为 25,768,755,200，第三名为 27,915,976,712。之后计量入口才将执行摘要与原生参考比对。原生程序和客户端共享部分定点与重放代码，因此样本另以 NumPy 检查距离、同分次序、表切分和尾块。证据见 `logs/csr35/independent-sample.jsonl` 和独立审查者的 `honest-sample.jsonl`。[最终有序结果比较](../crates/authentication/src/unified_query.rs#L671) · [独立期望](../dataset/sample/expected.json)

## 验收、性能证据及边界

| 验证项目 | 证据类型和结果 |
|---|---|
| 包与版本 | 本次实跑。5,605 个登记文件通过 SHA-256 检查。CSR35 新构建的 first-visit 为 `b97cf09e5c55207c8392eb1a4fa394e30304daf9f4e9b72069bf0e17ffbf043a`；CSR38 主审查复用同一工作区上次的 release `eff50275b5fa12ca25cd4d06ba377b6ba220858c82b0509c0ffc730996dc7a52`。独立审查者还用 CSR35 本次构建在 CSR38 复验了离线快照缺口。 |
| 普通与扩展测试 | 本次在新副本运行 `bash scripts/isolated.sh bash scripts/acceptance.sh all`，退出 0。Rust 147 通过、0 失败、4 项默认忽略；另以 release 单跑其中 3 项通过。Python 9/9。单独按名字运行逐 token 切表、VIDA 分组和尾部见证对照，分别确实命中 1 项。历史 Raw 10k 专用运行未重测。 |
| 协议回归和升级 | 本次实跑。四法诚实样本四种范围合计 16/16，正式接收器的现有拒绝项为 13、14、23、25。按名称可在 `sample/rejections.json` 追到覆盖的请求、码本与算术证明、文档/名单与重放、最终结果等核验环节。v1/v2 同版样本均通过，两种 Block 的发布/响应跨版本检查共 8 项按预期拒绝。合法升级后 Raw、VIDA 的实际公开包逐字节相同，两个 Block 的文档根及适用倒排根保留。见 `logs/csr35/compatibility.log`。[既有拒绝用例](../crates/authentication/src/unified_regression.rs) |
| 真实查询 | 本次实跑。LoTTE 的查询 0、2857 跑四种方法、四种范围，32/32，另用独立原生记录核对 32 项。MS MARCO 128D、1024D 分别跑查询 0、218、1731 的四种方法完整请求，各 12/12。1024D 的查询长度为 7、3、39 个 token。合计样本的 16 次，共 72 条记录和 72 条匹配的回执。见四个数据集各自的 `audit.json` 与 `records/`。 |
| 修复后两次运行对账 | 四个数据集共 72 次请求的执行摘要、请求/响应大小、逐项通信字节和阶段 pins 均与前一次修复验收一致。新制备样本的源摘要不同，原因是制备程序的二进制摘要进入来源标识；输入绑定一致，已单独核对两个二进制与签名清单字段。LoTTE 与 MS MARCO 使用原签名快照。见各数据集的 `comparison.json`、`logs/csr35/sample-source-diff.txt`、`logs/csr35/preparer.sha256`。[制备来源标识](../crates/gem-cli/src/full_snapshot.rs#L526) |
| 归档性能 | 本次运行 `python tools/verify_block_codebook_upgrade.py docs/evidence/block-codebook-v2.zip`，复算了历史上两种 Block 各自 v1/v2 的 512 条配对查询，共 2,048 条事务及回执。相同查询轨迹、1,024 候选与 Top-100 条件下，基础 Block 平均实测完整时延少 60.06 ms（配对 95% 区间 57.52～62.47 ms，493/512 条更快），倒排 Block 少 61.33 ms（59.04～63.62 ms，503/512 条更快）。两者每条 VO 均增加 93,259 B。剔除 8 条校准查询后平均分别少 60.26、61.32 ms。见 `archive-performance.json`。历史 LoTTE 512 查询运行另用登记的旧二进制摘要重审，原有 2,048 条记录与回执相符。 |

历史性能结论限于 CSR35 的 LoTTE 128D、16 线程、300 Mb/s 实际 TCP 回环和零额外 RTT。此次修复集中在离线检查、启动和运行记录，未采集新的 512 查询 v1/v2 配对延迟，也未重跑 6,980 条 MS MARCO 全集。本次 smoke 支持已测查询的正确性和字节开销对账。对线程调度、并发发布和任意输入的全部行为没有穷举证明。[历史配对实验设置](block-codebook-v2.md)
