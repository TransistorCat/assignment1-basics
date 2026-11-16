# 为已有 Transformer 增加 KV Cache

完成本作业后，你的同一个随机初始化模型能运行完整前缀生成、Prompt Prefill、单 Token Decode 和多 Token 增量推理，并能逐步验证 logits。

## 仓库检查与复用决定

已检查以下文件。

| 现有文件 | 已有能力 | 本实验的使用方式 |
| --- | --- | --- |
| `cs336_basics/transformer.py` | Pre-norm Block、残差、FFN、最终 RMSNorm 和 LM head | 创建现有 `TransformerLM`，将其中的模块交给实验包装器 |
| `cs336_basics/MHA.py` | 合并 QKV 投影、分头、RoPE、causal attention、输出投影 | 无缓存路径调用原 Attention；缓存路径复用投影与 `scaled_dot_product_attention` |
| `cs336_basics/Rope.py` | 预计算 sin、cos，接受显式 `token_positions` | 直接复用，不重新实现旋转公式 |
| `cs336_basics/FFN.py`、`RMSnorm.py` | 逐 Token 的 FFN 和归一化 | 使用现有实例 |
| `tests/adapters.py`、`tests/test_model.py` | 对现有模块和完整模型的快照测试 | 保持不变，实验有自己的测试目录 |
| `pyproject.toml` | Python 3.12–3.13、PyTorch、pytest、uv | 沿用依赖与 pytest 配置 |

原模型没有缓存参数，也不向调用者返回 K、V；原 Attention 的 mask 是正方形。缓存实验需要一个独立包装层来扩展接口。包装器只增加数据流，不另外设计 Transformer。它持有现有模型的 Embedding、FFN、Norm、LM head 和 Attention 实例；两种路径使用同一组参数。

还有一个广播细节：原 RoPE 把位置索引用于查表后直接与分头张量相乘。对 `[B,H,T,D]`，`[B,T]` 位置不能在任意 `B` 下正确广播。无缓存包装器使用全 batch 共享的 `[T]` 位置。缓存路径也采用共享绝对位置；所有 batch 样本长度相同。测试使用 `B=2,H=4`，避免 `B=1` 隐藏问题。

本实验不支持 padding、不同样本不同历史长度、滑动窗口、GQA、量化、beam search、缓存预分配或跨请求复用。先完成基础 MHA 推理。

## 统一接口与约定

符号：`B` 是 batch size，`H` 是头数，`D` 是 head_dim，`P` 是历史长度，`T` 是本次新增长度，`L` 是层数，`Vocab` 是词表大小。

| 对象 | Shape 或类型 |
| --- | --- |
| 本次 tokens | `[B,T]`，`torch.long` |
| Attention 输入 | `[B,T,d_model]` |
| 本次 Q、K、V | `[B,H,T,D]` |
| 历史 K、V | 各为 `[B,H,P,D]` |
| 更新后的 K、V | 各为 `[B,H,P+T,D]` |
| Attention scores | `[B,H,T,P+T]` |
| 共享位置索引 | `[T]`，`torch.long`，位于输入设备 |
| 允许参与注意力的 mask | `[T,P+T]`，布尔值；`True` 表示允许 |
| 模型输出 logits | `[B,T,Vocab]` |
| 一层 cache | `(K,V)` 元组，K 已经过 RoPE，V 未旋转 |
| 模型 cache | 按层排列的元组，每层一个 `(K,V)` |

`past_key_values=None` 表示空历史。`use_cache=False` 返回 `(logits,None)`；`use_cache=True` 返回 `(logits,present_key_values)`。每层 Attention 同样返回 `(output,present_key_value)`。不要把 cache 写成模型中的隐式全局状态。

不修改传入的旧 cache。新 cache 的历史前缀必须保留。不同层不能共享同一对 Tensor；缓存值也不能错误地复制自另一层。

模型需要检查：每层历史长度一致、层数正确，K 与 V 的 batch、头数、长度、head_dim、dtype、device 兼容。越界上下文、空输入和不合法 cache 抛出 `ValueError`。本实验只要求非空新输入；生成零个新 Token 则是合法的空操作。

## Part 1：观察完整前缀的重复计算

### 背景

不带缓存时，每一步模型都重新处理当前完整前缀。虽然只需要最后一个位置的 logits，前缀位置的 Embedding、投影、Attention 和 FFN 仍会重新运行。随机初始化不会产生有意义的文本，但足以观察这个过程。

### 任务

完成 `generate.py` 的 **TODO P1：`generate_uncached`**。返回 `GenerationResult`，其中 `tokens` 包含原 Prompt 和新生成的 Token，`step_logits` 按生成顺序保存每次选 Token 前的 `[B,Vocab]` logits。

使用 greedy 策略，固定生成数量，不做 EOS 提前停止。每步使用最后位置的 logits 选择下一个 Token。不要修改调用者的 Prompt。零步生成返回原 Prompt 和空 logits 元组。两个生成函数均已经加上 `torch.inference_mode()`；调用入口使用 `model.eval()`。

运行 `python -m kv_cache_lab.generate --mode uncached --trace`。Prompt 长 5、生成 4 个 Token 时，模型输入长度依次是 5、6、7、8。记录各层的输入、Q、K、V、scores Shape。

现有 Attention 不公开中间 scores。无缓存 trace 的 `shape_source=baseline_contract` 表示：QKV 投影输出由 hook 实际观察，分头 Shape 和 scores Shape 按现有实现的轴契约推导；没有再次计算 Attention。缓存路径的 trace 则要求从实际中间 Tensor 记录 Shape。不要把前者误认为显存分配记录。

验收：`pytest kv_cache_lab/tests/ -v -k 'uncached or reuse'`。

**Hint 1：**先手动列出“Prompt 预测的第一个新 Token”和“第二次 Forward 输入”的关系。一个 Forward 的输出不会自动把选择的 Token 写回输入。

思考：哪些模块对历史位置重复执行？因果性是否保证历史位置的隐藏状态不会因为追加未来 Token 而变化？

## Part 2：保存与传递每层 KV Cache

### 背景

Prefill 同时处理整个 Prompt，并为每一层建立自己的历史状态。Decode 利用这些状态继续处理新增位置。Attention 的查询范围与键值范围不再总是相同。

### 任务

完成以下 TODO。

1. **P2-attention：`CacheAttention.forward` 的缓存分支。**复用 `self.base.qkv_proj`、`self.base.out_proj`、`self.base.rope` 和已有的 `scaled_dot_product_attention`。新投影的序列维只能是 `T`。返回新的 `(K,V)`。
2. **P2-block：`CacheBlock.forward` 的缓存分支。**保持原 Block 的残差和 pre-norm 语义。只为本层传递本层的状态。
3. **P2-model：`CacheTransformerLM.forward` 的缓存分支。**按层路由状态，返回当前新增位置的 logits 与全部层的新状态。实现接口检查。
4. **P2-generation：`generate_cached`。**首次处理整个 Prompt；之后的模型调用只传入新增 Token 和显式 cache。

先在纸上写出 Prompt 长 5 时，Prefill 与下一次单 Token Decode 各张量的 Shape，再运行对应测试。位置与 mask 的两个工具函数在 Part 3 完成；因此两个 Part 的实现会有依赖。建议先完成 Part 3 的小函数测试，再返回本 Part。

生成 `N>0` 个 Token 需要一次 Prefill 和 `N-1` 次 Decode。Prefill 的最后位置 logits 已经能选择第一个新 Token。最后一个生成 Token 不需要再次送入模型。因此最后返回的工作 cache（如保留用于观察）的长度是 `Prompt长度+N-1`，不要为凑长度多做一次 Forward。

验收：用 `-k prefill`、`-k decode_grows` 和 `-k layers` 分组运行测试。

**Hint 1：**比较“下一次查询仍然需要哪些历史信息”和“哪些历史结果不会随未来输入改变”。注意每层隐藏状态不同，所以每层的缓存内容也不同。

## Part 3：RoPE、绝对位置与矩形 mask

### 背景

RoPE 的位置属于整段序列，而不是当前这次 Forward 的局部编号。历史 K 在保存时已经旋转，再旋转会改变它表示的位置。

### 任务

完成 **P3-position：`make_positions`** 和 **P3-mask：`make_causal_mask`**，并将它们接入缓存 Attention。

Prefill 已处理位置 `[0,1,2,3,4]` 时，单 Token Decode 使用 `[5]`。随后再输入两个新 Token，位置是 `[6,7]`。只对本次 Q、K 应用 RoPE；不旋转 V，也不重新旋转历史 K。

mask 的行对应当前查询，列对应历史加当前的所有键。某个查询只能看到不晚于自己的绝对位置。单 Token Decode 与多 Token 增量输入都要满足这一条件。不要把局部左上角三角形直接用于有历史的矩形 scores。

本实验的 `make_positions` 返回 `[T]`，所有 batch 共享它。位置工具需要拒绝 `P<0` 或 `T<=0`。模型负责拒绝 `P+T>max_seq_len`。不要扩大或修改原 RoPE 的查表 buffer 来绕过上下文限制。

测试不仅检查最终 logits，还通过 RoPE hook 检查每次实际传入的位置，通过缓存前缀快照检查历史值保持不变。多 Token 测试也会改变块内的未来 Token，验证更早输出不受影响。

验收：`pytest kv_cache_lab/tests/ -v -k 'positions or rope or history or mask or chunk'`。

**Hint 1：**把每个 query 和 key 标上绝对位置，再画“允许看见”的格子。不要先从 `tril` 的参数开始猜。

## Part 4：验证与性能实验

### 实验 A：逐步比较 logits

运行 `python -m kv_cache_lab.generate --mode compare --new-tokens 8`。入口在 CPU FP32 上使用同一模型、同一 Prompt、同一参数和 greedy 策略，比较每一步 `[B,Vocab]` logits，再比较 Token ID。

默认阈值为 `rtol=1e-4, atol=1e-5`。`torch.testing.assert_close` 的误差判断同时考虑绝对和相对误差，参见 [PyTorch 2.11 测试文档](https://docs.pytorch.org/docs/2.11/testing.html)。如果不通过，先找第一个分歧的位置，不要直接放宽阈值。

测试还提供固定 Token 序列的分块比较：每次用完全相同的 Token 继续计算，比较新增位置的全部 logits。这能把数值问题与 greedy 选择后轨迹分叉的问题区分开。

### 实验 B：追踪 Shape

给 `CacheAttention` 的缓存分支接入已提供的 `ShapeTrace.record`。每次每层记录一条事件，字段为 `layer`、`phase`、`input_shape`、`q_shape`、`k_new_shape`、`v_new_shape`、`k_shape`、`v_shape`、`scores_shape`、`cache_length`、`positions`、`shape_source`。

`phase` 为 `prefill` 或 `decode`，`shape_source` 为 `actual`。Shape 保存为整数元组，位置保存为整数列表。Q、K、V 对应分头后的张量，`k_shape`、`v_shape` 对应完整缓存。已有 SDPA 函数不公开 scores；可以从实际 Q 与完整 K 的 Shape 记录 scores 的逻辑 Shape，不必为日志再做一次矩阵乘法。此字段是形状观察，不是分配测量。

记录一个 5 Token Prefill、一次单 Token Decode 和一次双 Token 增量输入。对照统一接口表，检查各层 cache 长度。

### 实验 C：重复测量性能与内存

运行 README 的性能命令。计时工具已经提供，不需要你编写另一套推理循环。

- Prompt 长度固定为 16、32、64、128；每次生成 16 个 Token。
- 每种路径先 warmup，测量时交替执行顺序，每轮都从空 cache 开始。
- 单线程 CPU、FP32、eval、关闭梯度，计时区间禁止 trace 打印。
- JSON 输出两种生成的总耗时中位数、Prefill Forward 耗时中位数、Decode Forward 的逐步耗时中位数、每轮 Decode 平均耗时的中位数，以及最终 cache 的逻辑字节数。
- 总耗时包含 Python 循环、greedy、拼接、保存 logits 和计时 hook；单步耗时只包住模型 Forward。Prefill 不含第一步选 Token 的时间。`N=1` 时没有 Decode，平均值为 `null`。
- cache 字节数只统计最终持有的 K、V Tensor，不是进程 RSS，也不是 `torch.cat` 的瞬时峰值或内存带宽。旧缓存和新缓存同时存在时，实际峰值可能更高。

模型构造、Prompt 生成和一致性检查都在计时外。同一 Prompt 的两条路径会先做数值验证。工具按 `最长Prompt+生成数` 分配上下文，所以 128 Token Prompt 不会挤占生成预算。不要因某次较慢而删除测试样本。

小模型 CPU 不一定加速。Python 调度、hook、`torch.cat`、内存复制和计时本身都可能抵消节省。记录真实数据，并解释结果。若希望进一步研究，可参考 [PyTorch benchmark 工具文档](https://docs.pytorch.org/docs/2.11/benchmark_utils.html)，但不必更换本实验的计时器。

提交一张结果表，列出 Prompt 长度、无缓存总时间、有缓存总时间、Prefill 时间、Decode 平均时间和 cache bytes。附上 CPU、PyTorch 版本、线程数、warmup、重复次数和每步生成预算。

### 实验 D：从 Shape 估算计算与存储

只使用下面的公式提示，自己推导答案。

- 稠密矩阵乘法 `[m,k] @ [k,n]` 约有 `mkn` 次乘加；若一次乘法和一次加法各计一个 FLOP，则约为 `2mkn` FLOPs。
- 分别对 `QKᵀ` 与 `AV` 代入实际 Shape，然后计入 batch、head 和 layer 的份数。不要把 head_dim 与 d_model 重复相乘。
- Tensor 的逻辑存储等于元素个数乘每元素字节数。分别统计 K 与 V，考虑层数和 batch。

请回答：

1. 完整前缀长度为 `S` 时，一层无缓存 Attention 的两个矩阵乘法各有多少乘加？
2. 历史长 `P`、新增长 `T` 时，对应的数量是多少？令 `T=1`，比较其增长趋势。
3. 生成 `N` 个新 Token 时，如何把每次无缓存前缀长度代入并求和？有缓存时如何把一次 Prefill 与后续 Decode 分开？
4. 每追加一个 Token，各层缓存一共增加多少字节？多 Token 新增又如何变化？代入默认模型和 FP32 自行计算。
5. 缓存避免了哪些历史位置的投影、FFN 和 Attention 计算？哪些当前查询与历史键的计算仍然需要？
6. 估算 `torch.cat` 每步复制的缓存量，解释它为何可能造成额外开销。为什么不能由 FLOPs 比例直接宣称实际加速比？

**Hint 1：**从单层、单头、单个样本出发，先把每次矩阵乘法的三个轴写全，再加入其余份数。

## 完成检查

运行全部实验测试，确认没有 skip 或 xfail。测试须通过逐步 logits、分块输入、batch、层间独立性、历史不变性和上下文边界检查。生成入口输出逐步最大绝对误差；trace 能展示长查询变成单 Token 查询；性能入口输出真实重复测量结果。

最后写一页实验记录，解释第一处遇到的偏差、定位方法、最终 Shape 表和性能结果。进阶提示分别放在 `hints/hint2.md`、`hints/hint3.md`，这里只提供 Hint 1。
