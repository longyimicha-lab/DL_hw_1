# 第一次作业

作业内容为 **用 PyTorch 手写 Transformer，并加载 GPT-2 权重**。

`main.py` 使用 PyTorch 实现 GPT-2 的 Decoder-only Transformer，加载预训练权重后完成英文文本续写。包含因果多头自注意力、MLP、残差连接、LayerNorm、词嵌入和位置嵌入，未调用 `nn.Transformer` 或 `nn.MultiheadAttention`。

`transformers` 用于分词、读取预训练权重，以及与参考模型进行数值对照。

## 环境要求

- Python 3.11。
- CPU 即可运行，无需训练或准备数据集，需预留几 GB 可用内存。
- 首次运行需要联网访问 Hugging Face，自动下载 `openai-community/gpt2` 的权重和分词器。

## 安装与运行

克隆仓库后，进入包含 `main.py` 和 `requirements.txt` 的目录。

### Linux / macOS

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --check --max_new_tokens 12
```

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --check --max_new_tokens 12
```

如果已有 Python 3.11 环境，可以直接执行：

```bash
python -m pip install -r requirements.txt
python main.py --check --max_new_tokens 12
```

## 验证结果

`--check` 会将相同输入分别送入手写模型和 Hugging Face 参考模型，比较预测分数，检查权重映射及前向计算的一致性。

通过后，程序会打印“权重和前向计算对照通过”，随后由手写模型生成文本，输出运行设备、输入、完整文本和新增文本。

自定义输入示例：

```bash
python main.py --prompt "Once upon a time" --max_new_tokens 20 --check
```

请使用安装依赖时的同一个 Python 环境执行命令。输入与新增 token 总数不能超过 1024。

首次运行若下载失败，请检查 Hugging Face 网络访问。CPU 生成较慢时，可减少 `--max_new_tokens`。
