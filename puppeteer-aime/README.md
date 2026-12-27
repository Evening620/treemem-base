# ChatDev Puppeteer · Qwen3 / Skywork · AIME

本目录是独立实验。upstream/ 随包保存 [OpenBMB/ChatDev puppeteer](https://github.com/OpenBMB/ChatDev/tree/b24e6e6bd00bb04d317e0447cb7acb1e4973c83a) 的 git archive 原始快照，含上游示例日志。运行入口为本目录的 00_setup.sh、01_serve.sh 和 02_run.sh。无需原版 OpenAI、Bing 密钥。压缩包含两个 30 题数据集，不含模型、客户端环境或训练权重。

## AutoDL

使用 Linux、Python 3.11 或 3.12、空闲 NVIDIA GPU。单卡同时常驻两个模型，建议至少 32 GiB，显存余量受上下文和运行环境影响。默认 GPU 0，端口 8600、8601。检查 nvidia-smi 后再启动。不要在已满载的卡上叠加服务。

终端一，已有 treemem-base 模型和 vLLM 环境时执行

```bash
cd /root/autodl-tmp
unzip puppeteer-aime.zip
cd puppeteer-aime
bash 00_setup.sh client
bash 02_run.sh check
bash 02_run.sh mock
PILOT_GPUS=0 bash 01_serve.sh
```

全新机器将 client 改为 all，准备客户端、vLLM 0.11.0、Transformers 4.57.1 及缺失模型。自动查找 ../treemem-base 和 /root/autodl-tmp/pupeteer-base 等目录。自定义位置时，在启动前设置 MODEL_DIR 为含 Qwen3-4B-Instruct-2507 的目录，SKYWORK_DIR 为含 Skywork config.json 的目录，VLLM_VENV 为 vLLM 环境根目录。可在两个终端同时 export PUPPETEER_PORT=8700 更换端口对。客户端的 EXP_PYTHON 若手动指定，需为已安装 torch、numpy、modelscope 的 Python 绝对路径。

等终端一打印 SKYWORK READY，保持运行。默认用 Transformers 参考向量校验 vLLM 返回的最后一层隐藏状态，再启动评测客户端。

终端二

```bash
cd /root/autodl-tmp/puppeteer-aime
bash 02_run.sh smoke
bash 02_run.sh full --seed 7 --data-seed 2025 --paths 4 --depth 5 --max-tokens 3072
RUN=runs/reinforce-full-p4-d5-s7
cat "$RUN/train.json" "$RUN/aime25.json"
zip -r puppeteer-results.zip "$RUN" -x '*/.lock'
```

mock 用玩具算术验证流程，smoke 用真实模型训练 2 题并测试 1 题，full 独立从随机初始化开始，AIME24 按 data-seed 打乱训练一遍，每题更新一次。AIME25 在 eval、无梯度、无优化器条件下测试。相同命令按题恢复。变更源码、数据、配置或模型服务配置时需先保留旧结果到其他目录。若按上游 policy.json 的候选上限做六路径实验，另运行 bash 02_run.sh full --paths 6。

## 算法和复现边界

- extract_policy.py 从固定快照的 REINFORCE_continuous.py 提取 MLP 和原始方法，包括初始及迭代路由、轨迹复制、阈值选择、折扣回报、成本结算、熵和更新。comparison/policy.py 是已生成并排版的副本。去掉全局配置依赖、单例和调试打印，简化一次指标张量复制。comparison/episode.py 负责 CPU 初始化、调度和 Skywork 状态适配。上游原始 policy.json 由运行时直接读取。
- Qwen/Qwen3-4B-Instruct-2507 承担所有角色与路径答案聚合，temperature 0.7、top_p 0.9。Skywork/Skywork-Reward-V2-Qwen3-8B 仅作冻结的状态编码器，使用最后有效 token 的 4096 维原始隐藏向量。奖励头不进入策略损失。两款模型均不微调。
- 离线 AIME 保留原始角色中的 terminate、run_python、planning、reasoning、critique、reflect、question、summarize、conclude、modify，移除文件、Arxiv、Bing、Website。使用原始 general 提示词，按题共享角色对话，每条路径单独维护 workflow。Python 经 WASI 沙箱，JSON 格式修复最多两次。路径提取 FINAL ANSWER，非空候选用上游 GSM 聚合提示交给 Qwen，解析 0–999 整数。空路径或无效输出计错并弃票，同票取最后一个首次出现的并列答案。测试标签只在所有生成和投票结束后用于评分。
- 4096 → 512 → 128 → 32 → 10。阈值为 2/10，超过阈值时按概率降序最多选 3 个，否则无放回抽取 3 个。没有 Tree-GRPO、合法动作掩码、额外 Memory、熵分叉或共享 32 次调用预算。上游 global.yaml 留空的并行路径与最大步数使用其 README 示例 4、5。聚合、修复和工具后续调用也计入 usage。
- 逐路径正误奖励 +1 或 -1，按原版公式叠加终止项。每步按原对数成本乘角色因子及 2 × 4 × tokens / 100000，4 表示 Qwen 参数规模的十亿单位。达到深度时补一个终止策略动作。gamma 0.99，Adam 1e-4，sample_size 1。对完整路径求和负 log 概率乘折扣回报，减去路由熵之和，不使用 GRPO 或额外基线。
- 为使动作与实际执行路径对齐，超出并行上限的候选不会留下空轨迹。分叉前缀的奖励张量在结算前独立复制，避免原地成本乘法重复作用在兄弟路径。该版本为原算法的离线 AIME 移植，无法与原版在线 14 角色实验逐位等价。
- train/、aime25/ 下逐题记录决策概率、候选、实际动作、路径、工具输出、聚合答案、回报与消耗。共享前缀在路径日志重复，统计生成成本请用 usage。训练汇总为在线采样结果。checkpoint.pt 包含优化器、已完成题数和网络参数，router.pt 只含最终策略权重。
