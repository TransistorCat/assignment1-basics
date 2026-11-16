# Hint 3：接口与调试提示

本文件没有完整实现或伪代码。先完成你自己的草稿，再按现象定位。

## Part 1

`argmax` 的归约轴属于词表。查看 `keepdim` 如何影响结果 Shape。测试会用投影层 hook 记录每次真正处理的长度，不能用保存旧 logits 来模拟重新运行完整前缀。

## Part 2

现有投影在 `self.base.qkv_proj`，原投影输出包含三份 d_model。不要替换成一组重新初始化的 Linear。`torch.cat` 的 `dim` 要对应 cache 的序列轴。Block 里 norm 和残差仍使用本次输入；历史状态的职责由 Attention 承担。

模型层数错误应在遍历前报错。否则 `zip` 可能静默截断。检查旧 K、V 的 Shape 和 dtype，避免依赖矩阵乘法报出难以解释的异常。一次调用所需的新位置必须与缓存的实际长度一致。

## Part 3

复用 `RotaryPositionalEmbedding.forward`，不要重写正余弦公式。RoPE hook 的测试要求只观察到本次新位置。检查拼接操作两侧的 K 是否已经旋转，以及历史 K 是否意外再次进入 RoPE。

mask 的测试给出小矩形的期望布尔值。先在纸上验证这些格子，再考虑用张量广播表达位置间的关系。已有 SDPA 中 `True` 表示保留，这与某些其他接口的 mask 约定不同。

## Part 4

若只有第二步开始出错，优先记录位置、K 前缀、cache 长度和矩形 mask。如果第一个 Prefill 就有差异，先核对已复用模块的调用顺序和分头轴。

benchmark 的 Forward hook 已区分首次与后续调用。不要在计时内部增加 `print`，也不要把构建模型的时间加进某一种路径。结果接近噪声时，保留全部样本并如实说明。
