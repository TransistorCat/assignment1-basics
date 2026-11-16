# KV Cache 实践作业

为已有的 CS336 Transformer 增加 Prefill 和 Decode，保留原作业代码不变。模型随机初始化，只验证推理机制，不评价文本质量。所有核心算法仍是 TODO，没有参考答案。

## 开始实验

从仓库根目录运行。使用已有的 Python 3.12 环境，不需要下载模型、数据或安装额外依赖。

```bash
source .venv/bin/activate
pytest kv_cache_lab/tests/ -v
python -m kv_cache_lab.generate --mode uncached --trace
python -m kv_cache_lab.generate --mode compare --trace
python -m kv_cache_lab.benchmark --prompt-lengths 16 32 64 128 --new-tokens 16 --warmup 3 --repeats 10
```

也可以给每条命令加上 `uv run --no-sync`。测试命令只选择本实验；仓库原来的测试仍用 `pytest tests/` 运行。请使用 `python -m` 入口，不要直接执行实验目录中的脚本。

第一次运行测试会出现 `NotImplementedError`。这是待完成作业的预期结果；不要删除断言、跳过测试或填写参考答案。

## 阅读和完成顺序

1. 阅读 [assignment.md](assignment.md)，了解接口与验收条件。
2. 从 [generate.py](generate.py) 的 **TODO P1：`generate_uncached`** 开始。
3. 完成 [kv_cache.py](kv_cache.py) 的位置、mask、Attention、Block 和模型缓存路径。
4. 完成 `generate_cached`，再运行完整比较和性能实验。
5. 需要额外提示时，主动打开 [Hint 2](hints/hint2.md) 或 [Hint 3](hints/hint3.md)。

建议分两到三次完成，约 6–10 小时。Part 1 较容易；Part 2 中等；Part 3 的位置与矩形 mask 最容易出错；Part 4 需要认真定义计时范围。

## 文件职责

| 文件 | 用途 |
| --- | --- |
| `assignment.md` | 四个 Part、接口契约、Hint 1 和分析题 |
| `kv_cache.py` | 复用现有模块的包装器，缓存核心保留 TODO |
| `generate.py` | 两种生成函数 TODO、逐步 logits 比较和命令行入口 |
| `benchmark.py` | 已提供的计时、重复测量和逻辑缓存字节统计工具 |
| `tests/test_kv_cache.py` | CPU FP32 行为测试，无缓存参考来自已有模型 |
| `hints/hint2.md`、`hints/hint3.md` | 需要时再阅读的进阶提示 |

所有可运行入口固定 CPU FP32，默认单线程、随机种子 42、greedy 策略，无 EOS 提前停止。默认模型为 64 维、4 个头、2 层、词表 100、上下文 128。性能入口按最长 Prompt 与生成预算扩大上下文，避免 Prompt 为 128 时越界。
