# TreeMem Base

单方法运行 V1.5 Tree-GRPO（非 Stable），使用简洁角色指令和 Puppeteer 对话组装规则。默认从头训练 Router，按固定顺序打乱 AIME24 的 30 题训练一次，冻结后评估 AIME25 的 30 题。包含两份带哈希校验的数据文件（math-ai/aime24、math-ai/aime25）。沿用 Puppeteer 的策略网络、分层信用分配及 Skywork 服务。没有跨题记忆，不需要旧版源码、历史结果或 Router 权重。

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
export EXP_PYTHON=/root/autodl-tmp/pupeteer-base/.comparison-venv/bin/python  # 已有旧客户端时使用
bash 02_run.sh full
```

已有本项目的服务且 logs/skywork-ready.json 有效时，只需运行终端二。若客户端依赖需要安装，先将终端二的 EXP_PYTHON 在终端一也设置好。默认训练目录为 runs/treemem-tree-grpo-brief-puppeteer-full-b32-d5-s7/。同一命令可按题续跑，不读取旧版 Stable 断点。测试汇总保存在 eval-w0-b32/aime25.json。

## 简洁指令

题解角色以 600 token 为软目标，硬上限仍为 3072。空路径使用一种直接解法，已有候选只做针对性检查，遇到被截断的题解从最后可靠的一步继续。辅助步骤不覆盖上次题解的截断标记。Python 结果符合题意时直接复用。截断信号来自模型返回的 finish_reason，Router 的字符裁剪不会触发。逐题日志 cuts 为达到长度上限的生成次数与总生成次数，completion 为生成 token 数，二者都含修复。

## 实验协议

- comparison/prompts.py 定义角色职责。五个题解角色为 Reasoning、Reflect、Summarize、Conclude、Modify。其余为 Planning、Question、Critique、Run Python 和无生成的 Terminate。移除文件和原本屏蔽的在线动作，输出维数变为 10，不能直接加载旧版 14 维权重。题解角色要求推导及一个有效整数框，评分规则未额外拒绝纯框，避免混淆 Prompt 与评分变化。
- comparison/rollout.py 同一父节点按概率无放回采样，每个新节点重建合法动作集合，跨步可重复选人。保留熵阈值 0.98/0.997、目标 2/3/4 叉和多数票。训练默认每题共享 32 次生成、最大 5 步。预算紧张时可退化为单分支。温度 0.7，top-p 0.9，每次生成最多 3072 token。学习率 1e-4，熵系数 0.01，输入为 Identity，梯度裁剪 1，每题整树回传后做两次 Adam 更新。
- comparison/sandbox.py 使用 WASI Python，每次独立运行，不挂载宿主目录，不继承宿主环境。内存 256 MiB、10 秒时限、16 KiB 输出上限。支持 math、itertools、functools、fractions 和 SymPy。提取代码块，必要时打印末尾表达式。拦截简单的纯常量输出。常量检测属于启发式检查，可能误拒或漏检，不判断数学正确性。
- comparison/agents.py 在本层首轮调用结束后，先为每个存活子节点保留一次后续生成；有富余时按确定的边顺序对失败 Python 调用最多重试一次。修复带入问题、可容纳的历史、代码和错误摘要。执行失败、无输出、生成截断或常量检查失败都可触发。每次重试占一次生成额度，不新增树深或路由决策。失败工具输出不作为成功的 Workflow 证据，最终工具动作保留在 Python 角色对话中；成功结果由后续题解角色检查，不直接投票。代码执行成功仍可能得到错误数学答案。
- comparison/experiment.py 负责 checkpoint 和测试。输出 train.json、aime25.json 中 python 字段包括边数、首轮成功、重试、修复成功、最终成功。逐题 edges[].attempts 保存每次 Python 原文、处理后的代码、输出或异常及用量。usage.calls 包括修复，agent_counts 只统计动作边。config.json 记录配置、数据及源码哈希。训练、测试路由 CSV 按题刷新。

## 训练和测试的宽度

训练和测试均为每题最多 32 次生成，深度上限 5，默认 --test-width 0 表示整层不设宽度上限。各父节点按熵决定分叉数，最多 4 叉。prob 记录原始合法分布，draw_prob 记录同父无放回抽样的条件概率。测试冻结训练所得 Router。

## Puppeteer 对话与路由输入

本版取消 --history 选项。参考本地 Puppeteer 的 Reasoning_Agent、Workflow、Agent.simplified_dialog_history、AgentGraph.get_agent_dialog_history 和 RewardModelTokenRepresentation.truncate。训练和测试共用同一实现，路径分裂时各自继承对话快照，兄弟分支不共享可变对象。

- Agent 激活时恢复本角色以往多轮对话，替换 system。system 使用原版模板，包含 persona、题目和成功工具结果。每项工具结果最多 5000 字符。推理类 user 在简洁任务后放入星号包围的历史推理列表。工具请求不拼接推理列表。连续的 user 消息沿用原版合并规则。
- 推理角色的 assistant 按原版保存回复和本轮总 token 数构成的元组字符串。Workflow 中的推理结果只含回复正文。Python 继续直接生成代码并在 WASI 执行，角色对话记录规范化动作和成功的工具回执。失败时沿用预算内一次修复，不为成功结果追加 FINAL ANSWER 调用。
- 根节点 Router 只收到一条 system 消息。其余节点按路径角色顺序拼接每个角色当前的简化对话，重复角色也会重复拼接。只对 user 按原版星号正则做遮盖。内容超过 12000 字符时循环保留每条消息后 75%。Router 裁剪不会更改 Agent 再激活时的对话副本。
- 继续使用 Skywork 的最后位置隐藏向量、4096 维、关闭归一化与生成前缀。仅在 vLLM 明确返回上下文长度错误时重试缩短请求，计入 usage.context_retries。旧的 Flat 和 Structured 训练断点不会载入。
