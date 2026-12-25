# 用 PyTorch 手写 Transformer，并加载 GPT-2 权重

这是一个小作业规模的例子：输入英文开头，模型自动续写。核心模型约 200 行，只有一个 Python 文件，不需要训练、数据集或显卡。

这里“从零实现”指自己编写模型结构和推理流程；参数使用已经训练好的 GPT-2 权重，不是从随机参数开始训练。GPT-2 属于仅解码器（Decoder-only）Transformer，没有 Encoder 和交叉注意力，不是原始论文完整的 Encoder–Decoder 翻译模型。

## 1. 文件

```text
transformer_homework/
├── main.py
├── requirements.txt
└── README.md
```

`main.py` 包含多头因果自注意力、MLP、残差连接、LayerNorm、词与位置嵌入、权重转换、贪心生成循环。没有调用 `nn.Transformer` 或 `nn.MultiheadAttention`；`transformers` 负责分词、读取预训练权重，以及可选的对照验证。

## 2. 在 VS Code 中运行（Windows）

### 准备环境

1. 安装 64 位 Python 3.11 和 VS Code。安装 Python 时勾选“Add python.exe to PATH”。
2. 在 VS Code 扩展中安装 Microsoft 发布的 **Python** 扩展。
3. 用“文件 → 打开文件夹”打开 `transformer_homework`，确保左侧能看到 `main.py` 和 `requirements.txt`。
4. 用菜单“终端 → 新建终端”打开 PowerShell，确认终端当前目录就是这个文件夹。

### 安装依赖

在终端依次执行：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

如果没有 `py` 命令，确认 `python --version` 是 3.11 后，把第一条改为 `python -m venv .venv`。

本示例直接使用虚拟环境中的 Python，无需执行激活脚本，也不需要修改 PowerShell 的执行策略。

按 `Ctrl+Shift+P`，运行 **Python: Select Interpreter**，选择本文件夹里的 `.venv\Scripts\python.exe`。这是 VS Code 官方的解释器选择方式：[官方环境文档](https://code.visualstudio.com/docs/python/environments)。

### 第一次运行

```powershell
.\.venv\Scripts\python.exe main.py --check
```

首次运行需要能连接 Hugging Face，自动下载分词器和大约 550 MB 量级的模型权重，耗时取决于网络。后续会优先使用下载缓存。加载期间参考模型与手写模型同时在内存中，CPU 运行也需要预留几 GB 可用内存。

`--check` 会把相同 token 输入手写模型和参考模型，比较全部预测分数。误差在设定的浮点容差内才会打印“权重和前向计算对照通过”。随后参考模型被释放，文本由手写模型生成。

正常输出包含运行设备、输入、完整文本和新增文本。具体生成内容以实际运行结果为准。

### 更换输入

```powershell
.\.venv\Scripts\python.exe main.py --prompt "Once upon a time" --max_new_tokens 30
```

```powershell
.\.venv\Scripts\python.exe main.py --prompt "Machine learning is" --max_new_tokens 20
```

参数含义：

| 参数 | 用途 |
| --- | --- |
| `--prompt` | 输入文本，默认是一句英文开头 |
| `--max_new_tokens` | 最多新增多少个 token，默认 40 |
| `--check` | 可选，检查加载权重后与参考模型的数值一致性 |

token 是分词单位，不一定等于一个单词。输入 token 数加上要求新增的 token 数不能超过 1024。

## 3. 代码怎样工作

```text
英文输入
  ↓ 分词
token ID
  ↓
词嵌入 + 可学习位置嵌入
  ↓
12 个 Transformer Block
  每层：LayerNorm → 因果多头注意力 → 残差相加
        LayerNorm → MLP → 残差相加
  ↓
最终 LayerNorm → 词表预测分数
  ↓
取最后一个位置分数最大的 token，拼回输入，循环生成
  ↓ 解码
续写文本
```

注意力的计算是：`softmax(QKᵀ / √d + mask)V`。因果 mask 遮住未来位置，保证模型预测下一个 token 时不能看到未来内容。

为了直接加载权重，结构必须与预训练模型对齐：层数、隐藏维度、注意力头数、位置嵌入、归一化顺序和激活函数都要一致。不能随便写一个 `nn.Transformer`，就认为可以加载任意预训练权重。

官方 GPT-2 使用 `Conv1D` 存储部分线性层权重，布局为 `[输入维度, 输出维度]`；本实现使用 `nn.Linear`，布局为 `[输出维度, 输入维度]`。`load_hf_weights()` 对注意力和 MLP 中对应的权重矩阵执行转置，然后严格检查参数形状并加载。参考：[Hugging Face 对应版本实现](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/gpt2/modeling_gpt2.py)。

这是仅推理的精简版本：省略了推理时不起作用的 Dropout，使用 `eval()` 和 `inference_mode()`，没有训练循环、批量补齐、采样或 KV Cache。每生成一个 token 都重新计算已有序列，适合短文本演示。

采用的 GPT-2 约 1.24 亿参数、主要面向英文，适合文本续写；它不是聊天模型，中文或复杂指令效果有限。模型结构为 12 层、12 个头、隐藏维度 768，最大位置数 1024。参考：[模型说明](https://huggingface.co/openai-community/gpt2)、[模型配置](https://huggingface.co/openai-community/gpt2/blob/main/config.json)。

## 4. 常见问题

- **提示 `No module named torch` 或 `transformers`**：在当前终端重新执行虚拟环境的安装命令，并确认 VS Code 选择的是本项目的解释器。
- **下载失败或超时**：确认当前网络可以访问 `https://huggingface.co/openai-community/gpt2` 后重试；无法联网时不能完成首次权重下载。也可以在能联网的机器上准备该模型的完整本地目录（包括 safetensors 权重、配置和分词器文件），复制过来后，把 `MODEL_ID` 改为该目录的路径。
- **CPU 生成较慢**：先把 `--max_new_tokens` 设为 10 或 20。此作业版本没有 KV Cache，长文本会更慢。
- **重复输出**：本例使用贪心解码，重复是可能的。作业重点是模型实现、权重加载和推理流程。

## 5. 作业说明可以这样写

本实验使用 PyTorch 实现了仅解码器 Transformer，包括多头因果自注意力、前馈网络、残差连接、层归一化和位置嵌入。通过参数名称匹配与矩阵转置，将 GPT-2 预训练权重加载到手写模型中；使用贪心解码完成英文文本续写，并提供与参考模型预测分数对比的功能，以验证权重映射及前向计算的一致性。

提交时附上 `main.py`、`requirements.txt` 和自己实际运行的终端截图即可；如果老师另有格式要求，按老师要求提交。

## 6. 已完成的验证

在 Windows、Python 3.11.9、PyTorch 2.5.1、Transformers 4.44.2、CPU 环境实际执行：

- 用随机初始化的小尺寸参考模型核对不同序列长度下的预测分数，最大绝对误差约 `5.96e-8`。
- 检查因果遮罩、嵌入权重共享、贪心生成结果、结束 token 停止，以及输入长度等边界检查，均通过。
- 下载真实 GPT-2 预训练权重并执行 `main.py --check --max_new_tokens 12`，预测分数对照通过，最大绝对误差约 `6.10e-5`；随后完成文本续写。不同机器上的浮点误差可能略有差异。

真实预训练模型的本次输出为：

```text
输入：The future of artificial intelligence is

完整文本：
The future of artificial intelligence is uncertain.

"We're not sure what the future
```

这里只要求新增 12 个 token，因此会在句子中间停止。这是实际运行结果，不是保证每次环境都输出完全相同的文本。CUDA 路径未在本机验证。
