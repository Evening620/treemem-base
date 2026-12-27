# TreeMem Role-Aware

基于 Brief2000 的独立对照实验。沿用非 Stable Tree-GRPO、Qwen3-4B-Instruct-2507、Skywork、分支独立对话、根投票、0.8 和 0.9 熵阈值、深度 5、每题最多 32 次生成（含修复与工具二次问答），seed 7。AIME24 训练 30 题，冻结后 AIME25 测试 30 题。

## AutoDL

上传 treemem-role-aware.zip 到 /root/autodl-tmp，和原实验并排解压。复用原模型和环境。终端一执行

```bash
cd /root/autodl-tmp
unzip -o treemem-role-aware.zip
cd treemem-role-aware
bash 02_run.sh check && PILOT_GPUS=0 bash 01_serve.sh
```

选择空闲 GPU。默认端口为 8700 和 8701。若被占用，先在两个终端都执行 `export ROLE_PORT=8800`。缺少 CPU 工具时运行 `bash 00_setup.sh client`。保持终端一运行，等到 SKYWORK READY 后在终端二运行

```bash
cd /root/autodl-tmp/treemem-role-aware
bash 02_run.sh full
```

可选先跑 `bash 02_run.sh smoke`，单独训练 2 题和测试 1 题。full 中断后同命令按题续跑。结果在 runs/treemem-role-aware-full-b32-d5-s7，完成后执行 `bash 03_pack.sh`，输出 /root/autodl-tmp/treemem-role-aware-results.zip。

## 核查项目

- comparison/prompts.py 使用分角色指令。软目标为 Reasoning 2000、Reflect 和 Modify 1200、Summarize 500、Conclude 300、Python 二次问答 1800。上述上限均为 3072，其他生成包括代码修复上限 1500。
- comparison/agents.py 在生成合法动作集合时屏蔽 Reflect。仅当路径已有题解角色或 Question 的非空输出时才允许选择。根节点、仅有计划、工具结果或 Critique 判定均不满足条件。冲突分支和末层同样执行该规则。仅检查角色和非空文本，不能保证实际推理质量。
- Critique 先给出检查，最后一行独立写 VERDICT: PASS、VERDICT: FAIL 或 VERDICT: UNKNOWN。无前文、截断、开头先给判定、重复判定、判定后追加文字均归 UNKNOWN。FAIL 阻止直接终止；训练时，识别出错误候选才获得原有检测奖励。UNKNOWN 延续基线逻辑，不视为 FAIL。
- 对话先给历史与证据，最后给角色任务。Agent 请求超长时优先移除旧轮次并缩短历史，保留题目和当前任务。Router 去除重复注入的 previous_reasoning 和 python_code 区块，保留星号、候选和角色任务，沿用原有 12000 字符裁剪。
- Python 要求单行单值，额外自检用 assert。一次失败修复和成功后二次问答均受预算约束。Critique 获取最近一次成功程序的源码片段，冲突时展示相关程序。五个题解角色只在有依据时提交盒装答案。沿用 Brief2000 计分，题解角色没有合法盒装整数时本步候选为空，没有额外过程奖励。
