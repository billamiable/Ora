# Ora Sim RL 并发采样与异步策略更新

本 fork 的工程验证覆盖 16 个独立 ABC MuJoCo 摆盘环境、单个或四个共享的 SGLang 调度器、独立的四卡 actor 和两次有效更新。仅验证计算链路，未检验收敛。

[查看本次 4+4 异步对照](performance/ora-score-centering.html) · [实测时间轴](performance/ora-score-centering.svg)

## 公开依据和实现选择

- [Ora 项目页 RL 部分](https://ora-omni.github.io/#rl) 说明从 mid-training 检查点出发，在 29 个 ABC 任务和 75 个推理任务上训练 200 次更新，Miles + SGLang，组大小 16，终局二值奖励，联合训练思考和动作，视觉编码器冻结。Dr. GRPO 按组减均值、不除以标准差，clip 0.2，Adam 学习率 2e-6。页面还描述了 KL 小于 0.01 和最多滞后一版的限制。
- 核查时[公开仓库](https://github.com/amazon-far/Ora/tree/851ec44c128d8507c576c1036290cf78af5b2fad) 的技术报告和 RL 训练仍标为待发布，未找到可核验的独立论文全文或完整官方 RL 配方。采用[公开 BF16 权重](https://huggingface.co/Amazon-FAR/Ora-BF16)。不能据此确认它与原始训练起点一致。
- 当前只做一项仿真任务，单组 16 局，策略最多滞后一版。官方项目页明确了 BF16/FP8 评测精度，未说明 RL 训推精度或环境并发数。这里的 16 并发与两端 FP8 前向都属于复现选择。固定分母、KL 估计、采样分布、量化梯度、优化器工作区和训推偏差校正都是工程选择。冻结图像编码与合并、动作编解码和草稿网络。输入嵌入、24 层 GDN、8 层全注意力、所有 MLP 和归一化、完整输出头共 8,985,383,424 个参数参与求导。优化前逐参数检查梯度存在，按模块检查非零范数和 BF16 权重变化。
- [Miles](https://github.com/radixark/miles/tree/6161844192f3068ddd75d5b592c2cb93464ee6a6) 提供逐 token 策略损失和截断重要性采样（TIS）。本地驱动负责调度，PyTorch/NCCL 负责数据并行，不依赖 Miles 的 Ray 或 Megatron 调度。

## 运行条件

Linux、Python 3.12、五张空闲 H20（热更新模式八张）、EGL 和 ABC 资产。第一张卡负责推理和渲染，物理仿真在 CPU 执行。四个训练进程按层重算，层输入移至页锁定主存。建议预留 300 GB 主存和至少 100 GB 临时空间。内存盘上的快照与轨迹同样占用主存。

从仓库根目录准备 [Ora 补丁版运行环境](../envs/sglang/README.md) 和 [ABC](launch-sim-playground.md)。实测 ABC 版本为 `48701ce5a242f5ce9e86b107aa5a2bff4448f870`。需有独立的 BF16 策略目录和已发布的 FP8 DFlash2 草稿权重。使用已有环境时可跳过重复下载。

```bash
scripts/playground_setup.sh --precision bf16 --skip-drafter
scripts/playground_setup.sh --precision fp8 --skip-policy
export SGLANG_PYTHON="$PWD/envs/sglang/.venv/bin/python"
export ABC_PYTHON="$PWD/envs/abc-sim/.venv/bin/python"
export MILES_ROOT="$PWD/.cache/miles"
deps="$PWD/.cache/rl-deps"
git clone https://github.com/radixark/miles.git "$MILES_ROOT"
git -C "$MILES_ROOT" checkout --detach 6161844192f3068ddd75d5b592c2cb93464ee6a6
uv pip install --python "$SGLANG_PYTHON" --target "$deps" hydra-core==1.3.8 omegaconf==2.3.1
uv pip install --python "$SGLANG_PYTHON" --target "$deps" --no-deps \
    sglang-router==0.3.2 fla-core==0.6.2 einops==0.8.2
export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
base="$PWD/.cache/models/policy"
draft="$PWD/.cache/rl-dflash2"
"$SGLANG_PYTHON" scripts/export/dflash2_to_sglang.py \
    --src "$PWD/.cache/models/dflash2-fp8" --dst "$draft" --target-tokenizer "$base"
```

在同一终端中选择空闲卡和新目录。可通过 `ABC_ROOT` 指定已有的 ABC checkout，通过 `--port` 改本机起始端口。

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4,5 bash scripts/online_rl.sh \
    --checkpoint "$base" --draft "$draft" --output "$PWD/outputs/plates-async" \
    --seed 1200 --chunks 80 --probe-chunks 32 --max-groups 3
PYTHONPATH="$PWD:$MILES_ROOT:$PYTHONPATH" "$SGLANG_PYTHON" -m pytest -q ora/tests/rl/test_online.py
```

快照须为单文件 `model.safetensors` 格式。H20 验证用 PyTorch 2.13.0+cu129、Triton 3.7.1、Transformers 5.19.0、SGLang 0.5.23+miles.de700e69、sglang-kernel 0.4.6.post1+cu129、FlashInfer 0.7.2。现有 H20 环境设置了 `SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1`，跳过 kernel 包版本检查。安装脚本未必默认选择这套 CUDA 版本。引擎检查本地补丁收据和文件。训练进程启用 expandable segments。采样子进程清除两种分配器环境变量，以免 CUDA IPC 在受限主机上因 pidfd_getfd 权限失败。实际模块路径、Git 版本和补丁摘要记录在各轮 `ready.json`。

## 行为分布与重算

1.  `service.py` 启动只监听本机的 16 个 ABC 锁步服务，固定任务 `load_plates_into_dish_rack`、场景 0、一只盘子、每块 5 步。每局重置，比较首帧和状态的联合摘要，使用独立策略种子。终局成功记 1，否则 0。同奖组不调用优化器，只能换一组种子重采，耗尽上限即报错。检查失败不会转成补采。
2. `fast.py` 启动 Ora 自带 overlay。用 BF16 作为唯一权重源，在线量化为 FP8 W8A8，目标语言投影逐 token 量化，视觉和输出头保留 BF16。FA3、视觉尾部图、breakable prefill、decode 图、DFlash2 文本 16 槽验证、动作跳过草稿并用 4 槽短验证。逐 token logprob 与可选的 DFlash 尾部融合图不兼容，显式关闭该融合图。动作投影限制到协议允许的子词表。调度器记录实际图执行和回退，逐次核查路由和投机目标分数。投机采样回退、关键路径缺失或分数检查失败都中止。
3. 首次强制思考，之后在思考、首动作码和完成符间采样，路由与动作温度 0.25，文本温度 0.65。无 top-k、动态温度或防重复替换。动作槽按协议顺序限制。观测、强制首 token 和强制后缀不计损失，文本自主停止符保留。最后一个未送入模型的哨兵不进入历史。每次追加都保留 token、行为分数、M-RoPE 位置、冻结图像特征和版本，决策掩码由 `replay.py` 的索引重建。
4. `policy.py` 重算完整时序。全注意力保留思考轮及其观测，普通动作轮仅在轮内可见。GDN 和卷积连续处理全部已消费 token，不裁掉淘汰轮。FP8 前向配 BF16 直通反传，未复用语言隐藏状态。FP8 和 BF16 数值、分块和递推内核差异会影响概率，低温动作尤其敏感。
5. 同组 16 局共享任务、首帧及状态摘要，每局独立会话和策略种子。首 token 和各投机决策按种子、轮次及已提交长度派生随机数。草稿为贪心提案，目标模型按合法分布采样，连续匹配时接受，否则提交首个不匹配的目标样本。动作与文本混批可能走长验证。逐次检查请求路由、视觉特征和图像摘要、动作回执、活动会话的 KV/GDN 槽位、历史长度和采样分数。80 块为上限，策略提前发出完成符时记录实际长度，排空执行队列后取终局指标。拒绝截断或无执行的轨迹。
6. A 在 v0 生成，更新 A 时并行采集 v0 的 B。消费 B 时由冻结的 v0 重算 old，由 v1 计算 current。逐局检查 `mean(expm1(current-old) - (current-old)) < 0.01`。这是行为样本上的漂移估计，使用相同后端，不代表精确 KL。任一局越界则整组作废，清除该组累积的影响（下一组首个微批覆盖累积区），重新部署 v1 采集 C。同版本重算越界直接中止。以 `exp(current-old)` 计算裁剪比率，另用 Miles TIS 的 `min(2,exp(old-behavior))` 校正训推后端差异，按局要求截断后有效样本比例超过 50%。TIS 有偏，不保证消除分布差异。版本门限、全同奖组和系统错误分开记录。
7. 优势在 16 局上统一减均值，按 `16 × (80+16) × 514` 固定预算归一化，不除以奖励标准差。四卡各处理四局，每次处理一局。梯度转 FP32 并 reduce-scatter 求和，分片传回 CPU 页锁定主存累积。每次更新前将累计梯度送回 GPU。Adam 在每个 rank 保留独立的四分之一 FP32 主权重、一二阶矩和 step，逐张量核对地址、步号及抽样内容摘要。GDN 中的 72 个 FP32 参数保持原精度，其他模型参数以 BF16 回写并 all-gather。单副本对照中，rank 0 发布完整策略，重新初始化推理进程、量化、图和会话，通过首层 MLP 量化字节和动作头样本校验，最后用 v2 重新采样 32 块。检查 `run.json` 中 `verified`、每次训练的 `rank-*.json`、每组的 `checks.json`。进程内连续训练，导出的是推理快照，不含跨进程恢复优化器的功能。
8. 可用 `CUDA_VISIBLE_DEVICES=1,2,3,4 "$SGLANG_PYTHON" -m torch.distributed.run --standalone --nproc-per-node 4 -m ora.tests.rl.check_sharded_adam` 在空闲卡上对照普通 Adam 的两步参数与状态。

## 四个常驻推理副本的在线热更新

启用 `--hot` 后，前四张可见卡各常驻一个 TP=1 的 SGLang 服务，每个服务同时运行四个独立环境。后四张卡常驻训练进程。预留连续 16 个端口，使用本机进程共享的独立内存盘目录。卡号按实际空闲资源调整。

```bash
out="$(mktemp -d /dev/shm/ora-fleet-XXXXXX)/run"
CUDA_VISIBLE_DEVICES=4,5,6,7,0,1,2,3 bash scripts/online_rl.sh \
    --checkpoint "$base" --draft "$draft" --output "$out" --hot \
    --seed 1200 --chunks 80 --probe-chunks 32 --max-groups 3
```

- `fleet.py` 先并行启动服务。预热后，各副本按相同方案重新打包 v0 并和常驻模型逐元素比对，再做定种子检查。每组只发一个版本。汇合全部 16 条轨迹后检查首帧、协议、策略版本和种子，在共享目录建立一份组索引。四个副本不单独计算优势。
- `actor.py` 保留优化器与主权重，仅由 rank 0 发布语言参数和输出头至内存盘。文件关闭、全部 rank 完成更新后才允许下发。A 更新与 v0 的 B 采样重叠。B 已全部结束且 v1 就绪时，v1 刷新可与 B 的门限检查重叠。若 B 未通过，先确认全部副本为 v1，再补采 C。每次 v2 回采后才允许释放训练状态。
- `hot.py` 使用已有 `Engine.collective_rpc` 进入调度进程，要求请求已排空、会话关闭。按固定版本的 Qwen3.5 权重布局重建融合投影、逐行 FP8 和尺度，应用草稿模型训练过的 mask 嵌入行。保留图已绑定的张量原址，刷新动作子头与 DFlash2 提案投影及尺度。计算结果与所有写入目标逐项对比。量化尺度取决于行极值，小步更新后可相同。核验地址、布局及派生张量后调用调度器的缓存清理接口重置 KV、GDN 和草稿池。新会话从零开始。
- 引擎和调度 PID、初始化次数、actor 指纹、四份副本的参数与尺度摘要须通过检查。所有确认齐备后才发下一批请求。失败即终止该次运行，不继续采样或切换到重启模式。每版本另做相同初态、固定种子的八块检查（两块试跑时，初始图像重复命中缓存，尚未观测到视觉图重放。保留校验并延长探针，记录 eager 次数），对比共同前缀行为分数。最终验证每副本一局。检查 `run.json`、各副本的 `ack-*.json`、`scheduler.jsonl` 和四份 `released-*.json`。
- 只验证单节点、四个单卡副本、固定模型与量化布局。使用共享内存盘传送权重，未实现跨节点传输、边采边改权重或故障回滚。引擎的通用加载接口不会自动验证本项目的动作子头和提案投影，因而使用专用的原位刷新操作。旧的单推理卡对照仍按版本重启。

## 可选的 bypass REINFORCE 与 score centering

在四副本启动命令末尾加 `--score-centering`。不加此开关继续使用原 PPO、旧策略重算和逐局 KL 门限。两个模式使用不同的新输出目录，不可中途切换。新模式要求 `--hot`，使用相同的 16 局、任务、80 块、版本锁、FP8 目标、冻结范围、固定训练分母和 Adam 状态。

参考 [PEAR 配置](https://github.com/billamiable/pear/blob/2ea4995688231fccd7cd62fbb77327ca973839c5/pear/configs/training.yaml) 和 [Fast-RUA 的 verl 补丁 0011 与测试](https://github.com/billamiable/Fast-RUA/blob/435f524542bac817afa925ea438a6ddd66b80520/3rdparty/verl/patches/0011-trainer-rollout-feat-score-centering-on-the-sampler-s-top-k-heads.patch)。PEAR 取 32 个候选并默认关闭 IS。本实验用补丁支持的逐 token 截断 IS，沿用 Ora 的上限 2。组内二值奖励减均值只产生优势 A。下面的校正作用于策略对数概率的梯度。

1. 请求 SGLang 的 `top_logprobs_num=32` 和实际采样的 ID 与 logp。这不截断生成词表。首位置使用协议处理后的 FP32 logits 再做 log_softmax，避免普通 log(softmax) 的下溢。DFlash2 取目标模型验证分数，引擎按实际提交数剔除未接受的投机行。调度器和客户端核对分数、长度、排序、重复 ID 和样本在头部内外的关系。缺失或不匹配直接失败。原始记录保留所有生成位置。只有一个合法 ID 的强制位置允许其余项为零概率。
2. Actor 按时间顺序加载，剔除环境输入、强制首 token 与后缀，保留自主路由、思考、停止与五个动作码。按每个位置的完整合法词表和实际温度归一化，再一次 gather 实际 token 和同一组 32 个 ID。采样项在 32 名之外时仍独立计分。视觉、位置及 GDN 历史与原路径相同。
3. 定义 q 为采样目标模型，p 为本次训练策略，H 为采样端给出的 32 项，w(r) = min(2, r)。取 ρ = max(1 − Σ_H q, 1e−6) / max(1 − Σ_H p, 1e−6)，α = ρ w(1/ρ)。以 sg 表示停止梯度，最小化

   `A [−sg(w(p_y/q_y)) log p_y + Σ_H sg(q_i w(p_i/q_i) − α p_i) log p_i]`。

   Miles 提供采样项的 TIS。第二项在加权以后相加，不能再乘采样项的权重。对尾部的近似假设 q 与 p 在头部以外成比例。只对两个 log p 求导，分母仍为全组固定预算。
4. v0 的 A 先更新到 v1。B 在采样中锁定 v0，训练时使用 v1 的 p 和实际 v0 的 q，不加载 v0 参考模型。只保留逐局 `mean(expm1(δ) − δ)` 诊断，δ = log p − log q。A 含训推后端误差，B 同时含后端误差和版本变化。无法由这个量还原旧路径的同后端版本 KL。没有旧策略前向、PPO 裁剪或 KL 拒绝。保留版本最多落后一版、非有限值、采样分数、每局截断权重 ESS 占比大于 50%、奖励、并发隔离和热更新检查。只允许全同奖组补采。
5. 按既有 B 通过路径补做 v1 的四局短回采，然后发布 v2 并再回采。v1 使用预留 C 组的前四个种子，其余种子跳过，使 v2 与旧版同为 1248–1251。两次短回采均不参与训练。

验证时在已准备的环境补装 pytest，执行 `PYTHONPATH="$PWD:$MILES_ROOT:$PYTHONPATH" "$SGLANG_PYTHON" -m pytest -q ora/tests/rl/test_online.py ora/tests/rl/test_centering.py`。四会话八块 H20 预检含 37 次请求、970 个生成位置、860 个有效决策。首位置、动作短验证和长验证均观察到图重放。调度器复核最大误差为 7.63e−6。860 个样本均落在返回头部，命中项与返回的采样 logp 逐项一致，头外情形另有单测。该预检不计入正式性能测试。下方 730 个决策的精度消融沿用原始实验，不能说明本校正消除了动作偏差。

## 训推概率偏差消融

在一张空闲卡上用 `CUDA_VISIBLE_DEVICES=1 bash scripts/ablate_online_rl.sh "$base" "$draft" "$PWD/outputs/paired"` 复跑。先建立父目录。实测两个回放服务分别使用空闲 H20，各服务只有一个会话并发，脚本默认串行。用 v0、种子 1200 和 1201 在线各采 24 块，再用相同原始图像与观测顺序在新会话强制回放。只替换已抽取的 ID，原始目标 logits 仍在协议掩码和温度下归一化。核对输入、位置、冻结视觉张量、可见性、决策索引、动作、token、版本和温度。FP8 回放和在线采样在全部 730 个决策上分数一致。思考包括自主路由与停止，排除强制开头和后缀。结果见 [逐类数据](ora-logprob-ablation.json)。

| 决策 | n | FP8 MAE / P95 | BF16 残余 MAE / P95 | MAE 下降 | 相对下降 |
|---|---:|---:|---:|---:|---:|
| 思考 |490|0.01791 / 0.11641|0.00497 / 0.03069|0.01294|72.27%|
| 动作首码 |48|0.55692 / 2.56921|0.62781 / 2.42482|−0.07089|−12.73%|
| 后四码 |192|0.96858 / 4.55450|0.95995 / 4.52295|0.00863|0.89%|
| 全部 |730|0.30339 / 1.83708|0.29709 / 1.79692|0.00630|2.08%|

MAE 和 P95 都基于同一决策的 |logp(actor) − logp(SGLang)|，单位为 nat。下降量定义为 FP8 减 BF16，相对值除以 FP8。两侧均从原始 BF16 目标策略加载。BF16 对照禁用目标与 actor 的 FP8，并将可用的已打包草稿展开为 BF16 执行，这无法恢复草稿量化前的精度。目标推理均用 FA3 和 DFlash2，但矩阵内核及草稿接受边界仍可能不同。训练端使用完整历史的 FLA 和 SDPA，服务端为增量状态与分块验证。两条短轨迹的条件分数不等于独立采样分布或任务成功率。思考偏差明显缩小，动作偏差大部分保留，无法把全部差异归因于 FP8。

### 逐 token 定位与未解决项

设置 `ORA_AUDIT=1` 后运行上面的消融脚本可额外生成 `audit-fp8.json` 和 `audit-bf16.json`。本次直接复用了首次消融保存的两条轨迹。只在单路强制回放启用输出头前的诊断缓冲和抽样点记录。正式训练不使用这些隐藏状态或分数。[诊断摘要、逐槽均值与前三个动作块示例](ora-logprob-check.json) 使用同一批 730 个决策。下表每格为平均绝对差 / P95 / 最大绝对差，单位 nat。

| 精度 | 部分 | 完整 actor 对服务端 | 服务端隐藏状态送入 actor 投影后对服务端 |
|---|---|---:|---:|
| FP8 | 思考 |0.01791 / 0.11641 / 0.70268|<0.00001 / <0.00001 / 0.00010|
| FP8 | 首码 |0.55692 / 2.56921 / 3.51275|<0.00001 / <0.00001 / <0.00001|
| FP8 | 后四码 |0.96858 / 4.55450 / 10.97427|0.02781 / 0.24116 / 0.48256|
| BF16 | 思考 |0.00497 / 0.03069 / 0.17437|<0.00001 / <0.00001 / <0.00001|
| BF16 | 首码 |0.62781 / 2.42482 / 3.97386|<0.00001 / <0.00001 / <0.00001|
| BF16 | 后四码 |0.95995 / 4.52295 / 11.65454|0.03515 / 0.30014 / 0.65940|

- `tap.py` 在链式约束之后、接受决策之前读取目标分布。按已提交的 token 前缀定位对应行，直接归一化后的逐 token 分数与返回值在两端 730 项的最大绝对差均为 0。独立检查前一个位置预测当前目标、首码路由集合与后续槽位、文本支持大小、强制首轮和后缀。输出头交叉投影保持原温度和支持集合。
- 种子 1200 的第一个 BF16 动作首码在完整重算时已有约 0.323 的绝对差，换成服务端隐藏状态后该位置对齐。第一次普通动作被淘汰后，第二块与第三块首码隐藏向量余弦约 0.9945 和 0.9769，第三块首码差约 3.97。两条轨迹均未把 DFlash2 的 mask 行 248075 作为实际输入。草稿仍用该行。首码使用完整输出头，后四码的子头映射与全头选行已在热更预检中核对。相同隐藏状态下后四码仍有小得多的偏差。
- 已将主要偏差定位到输出投影前的隐藏状态，尚未隔离首个偏离层。已核对输入、显式位置、视觉特征、会话保留长度和连续 GDN 输入，但未证明推理端每层 KV/GDN 数值与 actor 重算相同。矩阵形状、递推与分块、推理端投机提交路径均待进一步隔离。无证据支持改温度、删历史或改掩码，本轮保留原计算。没有可声称已修正的后测数据。
- 待官方训练代码公开后，比较其分块、可见性、M-RoPE、GDN 状态更新与动作投影，在同一批决策上重测是否消除偏差。当前不能用 TIS 或同版本 actor 一致性证明训推贴合，也不能据此推定对成功率、拒绝概率或吞吐的影响。

## H20 4+4 实测与复跑

- **[两版对照报告](performance/ora-score-centering.html)** · [同刻度时间轴 SVG](performance/ora-score-centering.svg) · [本次 JSON](performance/ora-score-centering.json)。下载 HTML 即可离线阅读，包含时间线，悬停或轻触区间可查看边界。
- [原版 4+4 报告](performance/ora-online-rl.html) · [原始 JSON](performance/ora-online-rl.json)。保留 `fed0eed` 中的文件，运行实现为 `9987c01`。原版 KL 比较同后端的 v0 和 v1，本次只顺带比较消费策略和实际采样分布，统计量不可直接相减。
- [1+4 重启诊断](performance/ora-online-rl-1plus4.html) 与 [更早的四局记录](performance/ora-online-rl-471f3bb.html) 单独保留。历史标识仅说明数据来源。

本次正式运行实现为 `2b7dbb0a811e36d5791751a4ed050bfbc20c0786`，工作树额外放入第二条提交的监控脚本。复跑时使用上文的环境、变量及新的空闲输出目录，`profile_online_rl.py` 会记录实际运行的 HEAD。若需要相同的实现标识，先在独立工作树检出上述实现，只复制 `scripts/profile_online_rl.py`，汇总时回到含报告的版本。

```bash
profile="$(mktemp -d /dev/shm/ora-center-XXXXXX)/trace"
CUDA_VISIBLE_DEVICES=4,5,6,7,0,1,2,3 "$SGLANG_PYTHON" scripts/profile_online_rl.py \
    --checkpoint "$base" --draft "$draft" --output "$profile" --hot --score-centering \
    --seed 1200 --chunks 80 --probe-chunks 32 --max-groups 3
"$SGLANG_PYTHON" scripts/compare_centering.py --trace "$profile" --prefix "$profile/comparison"
```

本次另传入 `--prior-trace` 指向原版的原始采集目录，离线核验首帧、状态、协议、温度、种子和生成序列。只有聚合 JSON 时可以省略，报告不会声称逐局比对。大体积模型快照、轨迹与图像均留在运行主机。若要运行默认的原版算法，去掉 `--score-centering`，用 `scripts/summarize_online_rl.py --trace "$profile" --data "$profile/result.json" --report "$profile/report.html"` 汇总。均使用独立目录，避免覆盖旧数据。

直接执行 `python3 scripts/compare_centering.py` 可从仓库两份 JSON 重新生成 HTML 与 SVG。执行 `python3 -m unittest discover -s ora/tests/rl -p test_online_profile.py` 检查原报告与新报告、时间边界、掩码和两次更新，无需 GPU。原版与本次各跑一次，完整墙钟包含初始化、重叠、校验、回采和退出。训练进程分阶段 CUDA 同步，主机时间取本机单调时钟。每 200 ms 采样整卡显存，可能遗漏瞬时峰值。本次没有评估收敛。

## SGLang Native 兼容性

[上游 #59852](https://github.com/sgl-project/sglang/pull/59852) 已合入 `89884902ff1fd1040709eb0e4a3472fd773eca2f`。在[检查的后续源码](https://github.com/sgl-project/sglang/tree/82b32b6a4df355a954a7308411a08963a251d1b4) 中可见显式 M-RoPE、按首 token 保留注意力和非负淘汰位置。现有 Ora overlay 使用负数编码在请求结束时提交选择性淘汰，还依赖 `capture_visual_features`、`one_model_visual_features` 和 `one_model_vision_tail_graph`。所查 Native 版本没有对应的同名契约，其依赖也变为 Torch 2.15.0、sglang-kernel 0.4.12、FlashInfer 0.7.8 的 CUDA 13 组合。这里做了源码和依赖核查，未安装或跑 Native。测量使用 Ora 仓库的推理路径，不能用于推断上游 PR 的加速。
