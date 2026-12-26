# TreeMem Base

基于 V1.5 Tree-GRPO Stable 的独立数学推理实验。默认从头训练 Router，按固定顺序打乱 AIME24 的 30 题训练一次，冻结后评估 AIME25 的 30 题。包含两份带哈希校验的数据文件（math-ai/aime24、math-ai/aime25）。沿用 Puppeteer 的策略网络、分层信用分配及 Skywork 服务。没有跨题记忆，不需要旧版源码、历史结果或 Router 权重。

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
zip -r treemem-base-results.zip runs/treemem-base-wor-structured-full-b32-d5-s7/ -x '*/checkpoint.pt' '*/.lock'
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

测试调用上限为 min(训练预算, 测试宽度 × 深度)，默认 20，含修复。--test-width 0 关闭层宽限制，测试和训练同预算。可以依次运行下面两个命令，用同一训练检查点做测试对照。切换测试宽度不会再调用模型训练。两种历史模式使用独立的 wor-structured 和 wor-flat 目录，不会加载旧的有放回训练断点。

```bash
bash 02_run.sh full
bash 02_run.sh full --test-width 0
```

默认训练目录 runs/treemem-base-wor-structured-full-b32-d5-s7/ 保存 train.json、router.pt 和 checkpoint.pt。测试摘要分别在 eval-w4-b20/aime25.json 和 eval-w0-b32/aime25.json。比较 correct、any_correct_rate、mean_calls、agent_tokens。每条边 prob 是去除同父已抽动作前的策略概率，draw_prob 是当前抽样条件概率。根基线和熵使用原合法分布，GRPO 更新按每次抽样的剩余动作集合计算概率比。

## 路径历史与对照实验

默认使用 structured。每个子节点继承父路径并追加自身角色及输出。comparison/history.py 从完整路径按需构建只读记录，重复调用的角色可以识别自己上次的尝试。所有信息都来自当前路径，不检索其他分支或其他题目，不增加模型调用。Router 继续使用原始历史和原有截断规则。

- Planning 只读题目。Reasoning 可用计划、反馈、问题和计算结果。Question 关注最近推理和已有问题。Run Python 可见计划、计算目标相关的推理及历史执行情况。
- Reflect 和 Modify 重点读取最近一次题解及其验证意见。Critique 检查最新候选。验证意见按路径步号关联，即使两次答案相同也能区分。工具执行成功只表示运行完成。
- Summarize 和 Conclude 优先保留路径内的候选值及验证状态，另列格式错误。空间不足时先保留近期候选，再按角色分配正文预算，长文本保留首尾。答案池只供阅读。最新题解仍更新当前答案，FAIL 仍阻止提交，跨分支仍使用有效叶子投票。
- flat 复用改动前的 Agent 输入逻辑。两种模式都从头训练各自的 Router，分别保存断点，不能从旧版 wor 目录续跑。对照可比较正确题数、any_correct_rate、agent_tokens 和 mean_calls。

```bash
bash 02_run.sh full --history structured
bash 02_run.sh full --history flat
```
