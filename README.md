# TreeMem Base

基于 V1.5 Tree-GRPO Stable 的独立数学推理实验。默认从头训练 Router，按固定顺序打乱 AIME24 的 30 题训练一次，冻结后评估 AIME25 的 30 题。包含两份带哈希校验的数据文件（math-ai/aime24、math-ai/aime25）。沿用 Puppeteer 的策略网络、分层信用分配及 Skywork 服务。默认关闭跨题记忆，不需要旧版源码、历史结果或 Router 权重。

## AutoDL 双终端

需 Linux、Python 3.11 或 3.12 及可用 NVIDIA GPU。训练客户端和推理服务在同一机器、同一目录运行。脚本自动探测先前的 /root/autodl-tmp/pupeteer-base/.vllm-venv 和常见模型目录。如路径不同，先在服务终端设置 MODEL_DIR 为含 Qwen3-4B-Instruct-2507 的父目录，SKYWORK_DIR 为含 Skywork config.json 的目录，VLLM_VENV 为 vLLM 虚拟环境目录。

已有推理环境和模型时的终端一

```bash
cd /root/autodl-tmp/treemem-base
bash 00_setup.sh client
bash 02_run.sh check
bash 01_serve.sh
```

client 只准备客户端依赖、验证数据和沙箱、运行单元测试。首次创建 WASM 缓存需要一些时间。全新机器可将 client 换成 all 准备模型和推理环境。已有的旧项目服务若占用 8100/8101，请先确认其任务结束再关闭。新的服务要在本目录启动，看到 SKYWORK READY 后保持运行。

终端二

```bash
cd /root/autodl-tmp/treemem-base
bash 02_run.sh smoke
bash 02_run.sh full
```

smoke 独立训练 2 题并测试 1 题。mock 仅用玩具算术走通流程，无需 GPU。09_run.sh 与 02_run.sh 等价。重复命令按题恢复。改变代码或参数前请保留原目录以便复现，配置不一致禁止混合续跑。

```bash
bash 02_run.sh full --budget 16 --depth 5 --seed 7
zip -r treemem-base-results.zip runs/treemem-base-wor-full-b32-d5-s7/ -x '*/checkpoint.pt' '*/.lock'
```

上面两条分别是可选的 16 次实验、默认 32 次实验的打包示例。目录名包含模式、预算、深度和种子。

## 实验协议

- comparison/prompts.py 定义角色职责。五个题解角色为 Reasoning、Reflect、Summarize、Conclude、Modify。其余为 Planning、Question、Critique、Run Python 和无生成的 Terminate。移除文件和原本屏蔽的在线动作，输出维数变为 10，不能直接加载旧版 14 维权重。题解角色要求推导及一个有效整数框，评分规则未额外拒绝纯框，避免混淆 Prompt 与评分变化。
- comparison/rollout.py 同一父节点按概率无放回采样，每个新节点重建合法动作集合，跨步可重复选人。保留熵阈值 0.98/0.997、目标 2/3/4 叉和多数票。训练默认每题共享 32 次生成、最大 5 步。预算紧张时可退化为单分支。温度 0.7，top-p 0.9，每次生成最多 3072 token。Stable 学习率 1e-5，熵系数 0.05，梯度裁剪 1。
- comparison/sandbox.py 使用 WASI Python，每次独立运行，不挂载宿主目录，不继承宿主环境。内存 256 MiB、10 秒时限、16 KiB 输出上限。支持 math、itertools、functools、fractions 和 SymPy。提取代码块，必要时打印末尾表达式。拦截简单的纯常量输出。常量检测属于启发式检查，可能误拒或漏检，不判断数学正确性。
- comparison/agents.py 在本层首轮调用结束后，先为每个存活子节点保留一次后续生成；有富余时按确定的边顺序对失败 Python 调用最多重试一次。修复带入问题、可容纳的历史、代码和错误摘要。执行失败、无输出、生成截断或常量检查失败都可触发。每次重试占一次生成额度，不新增树深或路由决策。失败草稿仅归档，不写入后续分支历史；成功结果由后续题解角色检查，不直接投票。代码执行成功仍可能得到错误数学答案。
- comparison/experiment.py 负责 checkpoint 和测试。输出 train.json、aime25.json 中 python 字段包括边数、首轮成功、重试、修复成功、最终成功。逐题 edges[].attempts 保存每次 Python 原文、处理后的代码、输出或异常及用量。usage.calls 包括修复，agent_counts 只统计动作边。config.json 记录配置、数据及源码哈希。训练、测试路由 CSV 按题刷新。

## 训练和测试的宽度

训练保持原有熵分叉和整树预算，单个父节点至多 4 叉，整层可超过 4 个子节点。测试默认 --test-width 4，限制同一深度下所有父节点产生的子节点总数，包括终止动作。先为每个存活分支保留一次扩展，剩余位置按熵分配。若已有 4 条活跃路径，每条最多再走一步进入下一层。不是按分数淘汰路径的 beam search。

测试调用上限为 min(训练预算, 测试宽度 × 深度)，默认 20，含修复。--test-width 0 关闭层宽限制，测试和训练同预算。可以依次运行下面两个命令，用同一训练检查点做测试对照。切换测试宽度不会再调用模型训练。新采样版本使用独立 wor 目录，不会加载旧的有放回训练断点。

```bash
bash 02_run.sh full
bash 02_run.sh full --test-width 0
```

默认训练目录 runs/treemem-base-wor-full-b32-d5-s7/ 保存 train.json、router.pt 和 checkpoint.pt。测试摘要分别在 eval-w4-b20/aime25.json 和 eval-w0-b32/aime25.json。比较 correct、any_correct_rate、mean_calls、agent_tokens。每条边 prob 是去除同父已抽动作前的策略概率，draw_prob 是当前抽样条件概率。根基线和熵使用原合法分布，GRPO 更新按每次抽样的剩余动作集合计算概率比。

Summarize 只收到题干和截短后的本路径历史。它能比较同路径不同步骤产生的候选值与工具输出，看不到其他路径。跨分支汇总由有效叶子投票处理，同票按遍历先后决定。

## 冻结 Router 的跨题记忆消融

在服务就绪后执行。三个模式共用本版本同一训练检查点，测试目录分开。旧版源码哈希不同，已有同名训练目录需要先保留到其他位置。

```bash
for seed in 7 17 27; do
    for mode in off global state; do
        bash 02_run.sh full --seed "$seed" --memory "$mode" || exit 1
    done
    python3 compare_memory.py "runs/treemem-base-wor-full-b32-d5-s${seed}/eval-w4-b20"
done
```

- off 使用原路由。global 按角色统计偏好。state 额外匹配上一步角色、是否有答案、验证结论、是否处在最后一轮。根节点在相同 final 下共享偏好，不区分题型。
- 只从训练日志中至少两条子边的决策取样。用子树 value 减去同父子边均值，同题同键同角色先平均，再将各题结果相加除以支持题数加 3。单分支没有同状态对照，跳过。未见的键或动作偏置为零。测试不写回。
- 对合法概率乘 exp(bias) 后归一化，再执行原无放回抽样。父节点优先级和目标宽度仍用原始熵。路径、终止和工具修复会改变实际消耗。测试 decisions 记录 base_entropy 和调整后的 entropy，memory 中 base_prob、bias、support 的顺序对应训练配置 actions。
- 脚本报告每题平均调用和 token、含正确叶子的题数、胜负题号、动作序列变化题数。changed_prob 统计同状态下概率分布总变差距离超过 1e-6 的决策数，mean_tv 为平均距离。主要看 state 相对 off 和 global 的最终投票准确率，同时检查成本。跨种子先按题平均差值，再按题做配对 bootstrap，避免把同题多次采样视为独立样本。仅用训练集内部划分调参。

## 从第一版训练日志做两阶段混合检索（E5）

等原实验释放锁。在已有第一版 memory 接口的服务器仓库根目录添加 03_hybrid.sh 和 hybrid.py，保留当次训练的源码和 runs。单独的脚本不参与原训练入口的源码哈希。默认全量实验示例：

```bash
RUN=runs/treemem-base-wor-full-b32-d5-s7
bash 03_hybrid.sh inspect "$RUN"
# 后两步要求原服务已就绪
bash 03_hybrid.sh build "$RUN" --k 5 --tau 0.75
bash 03_hybrid.sh eval "$RUN" --width 4 --k 5 --tau 0.75 --temperature 0.1 --strength 1
```

输出在 RUN/hybrid/签名/ 下。签名包含训练配置、逐题训练日志和 hybrid.py。向量按节点缓存，测试按题续跑。同一签名改变 K、温度或阈值无需重编码。

1. inspect 离线重放训练日志。structure.json 的 forks 为多分支决策数，value_signal 为子树价值不同的分叉数，correctness_signal 用同样的逐层均值去掉 token 惩罚后再统计。loo_bucket 和 loo_global 是在相同可覆盖的非平局动作对上，用其余训练题预测留出题的动作优劣，预测平局计半分，先题内再跨题平均。结合 covered_pairs、unequal_pairs 和 covered_questions 判断覆盖。训练策略随时间变化且不同动作的下游采样不同，这是探索性相关信号。
2. build 只重编码训练题的多分支父状态，复用已记录的工具输出。bank.pt 保存归一化向量、来源、结构键和同父相对价值，保留零差异分叉。每个键使用有无答案、verdict、阶段和完整合法动作集合。最后一步优先标为 final。calibration 文件统计去除同题后的最近邻余弦分位数和命中数。loo_hit_ranking 只在命中且实际价值有差异的动作对上计算，未采样动作偏置为零，与 inspect 覆盖范围不同。用训练题确定阈值，避免按 AIME25 成绩挑参数。
3. eval 复用当前决策的原始编码，在桶内取余弦至少 tau 的前 K 条。对各动作在观测过它的邻居中按 softmax(sim/temperature) 加权，概率乘 exp(strength × 加权优势) 后归一化。无近邻时原样返回。沿用原熵分叉和同父无放回采样。复用匹配的 off 结果，缺失时在独立目录进行冻结基线测试。paired.json 列出最终正确数、含正确叶子的题数、调用、token、命中数、分布变化数及胜负题号。单题 decisions[].memory.neighbors 记录来源题号、父边编号、余弦和权重。
