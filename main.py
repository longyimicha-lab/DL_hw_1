"""手写 GPT-2 的推理结构，加载预训练权重，进行英文文本续写。"""

import argparse
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, GPT2LMHeadModel


MODEL_ID = "openai-community/gpt2"


@dataclass
class Config:
    vocab_size: int = 50257
    max_len: int = 1024
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    ln_eps: float = 1e-5


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        # 下三角为 True：每个位置只能看到自己及之前的 token。
        mask = torch.tril(torch.ones(cfg.max_len, cfg.max_len, dtype=torch.bool))
        self.register_buffer("mask", mask[None, None], persistent=False)

    def forward(self, x):
        batch, length, channels = x.shape
        head_dim = channels // self.n_head
        q, k, v = self.c_attn(x).split(channels, dim=-1)

        # [B, T, C] -> [B, H, T, D]，其中 C = H * D。
        q = q.view(batch, length, self.n_head, head_dim).transpose(1, 2)
        k = k.view(batch, length, self.n_head, head_dim).transpose(1, 2)
        v = v.view(batch, length, self.n_head, head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        scores = scores.masked_fill(~self.mask[:, :, :length, :length], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(batch, length, channels)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def forward(self, x):
        # GPT-2 使用 tanh 近似的 GELU，不能随意换成 ReLU。
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=cfg.ln_eps)
        self.attn = CausalSelfAttention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=cfg.ln_eps)
        self.mlp = MLP(cfg)

    def forward(self, x):
        # GPT-2 是 Pre-LN：先归一化，再计算子层，最后加残差。
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GPT2(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # 名称与预训练模型保持一致，方便按名称加载参数。
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(cfg.vocab_size, cfg.n_embd),
            "wpe": nn.Embedding(cfg.max_len, cfg.n_embd),
            "h": nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)]),
            "ln_f": nn.LayerNorm(cfg.n_embd, eps=cfg.ln_eps),
        })
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # 输入词嵌入和输出预测层共享权重。
        self.lm_head.weight = self.transformer.wte.weight

    def forward(self, input_ids):
        length = input_ids.size(1)
        if not 1 <= length <= self.cfg.max_len:
            raise ValueError(f"输入 token 数必须在 1 到 {self.cfg.max_len} 之间")
        positions = torch.arange(length, device=input_ids.device)
        x = self.transformer.wte(input_ids) + self.transformer.wpe(positions)
        for block in self.transformer.h:
            x = block(x)
        return self.lm_head(self.transformer.ln_f(x))  # [B, T, vocab_size]

    @torch.no_grad()
    def load_hf_weights(self, hf_model):
        source = hf_model.state_dict()
        target = self.state_dict()
        # HF 的 Conv1D 存储为 [in, out]，nn.Linear 存储为 [out, in]。
        transpose_names = (
            "attn.c_attn.weight", "attn.c_proj.weight",
            "mlp.c_fc.weight", "mlp.c_proj.weight",
        )
        converted = {}
        for name, parameter in target.items():
            weight = source[name]
            if name.endswith(transpose_names):
                weight = weight.t()
            if weight.shape != parameter.shape:
                raise ValueError(f"权重形状不匹配：{name}")
            converted[name] = weight
        self.load_state_dict(converted, strict=True)

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, eos_token_id):
        if input_ids.size(0) != 1:
            raise ValueError("此作业版本只处理单条文本")
        if input_ids.size(1) == 0:
            raise ValueError("输入文本不能为空")
        if max_new_tokens < 0:
            raise ValueError("生成 token 数不能为负数")
        if input_ids.size(1) + max_new_tokens > self.cfg.max_len:
            raise ValueError(f"输入和生成 token 数之和不能超过 {self.cfg.max_len}")
        self.eval()
        for _ in range(max_new_tokens):
            logits = self(input_ids)
            # 贪心解码：每次选择概率最大的下一个 token。
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if next_id.item() == eos_token_id:
                break
        return input_ids


def load_model(check=False):
    print("正在加载预训练权重，首次运行需要联网下载……", flush=True)
    reference = GPT2LMHeadModel.from_pretrained(
        MODEL_ID, use_safetensors=True, attn_implementation="eager"
    ).eval()
    hf_cfg = reference.config
    cfg = Config(
        vocab_size=hf_cfg.vocab_size,
        max_len=hf_cfg.n_positions,
        n_layer=hf_cfg.n_layer,
        n_head=hf_cfg.n_head,
        n_embd=hf_cfg.n_embd,
        ln_eps=hf_cfg.layer_norm_epsilon,
    )
    model = GPT2(cfg).eval()
    model.load_hf_weights(reference)

    if check:
        # 在 CPU float32 下比较每个位置、每个词的原始预测分数。
        ids = torch.tensor([[15496, 11, 616, 1438]], dtype=torch.long)
        with torch.inference_mode():
            expected = reference(ids, use_cache=False).logits
            actual = model(ids)
        error = (actual - expected).abs().max().item()
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
        print(f"权重和前向计算对照通过，最大绝对误差：{error:.6g}")

    # reference 只负责提供权重和可选对照；生成由手写模型完成。
    del reference
    return model


def main():
    parser = argparse.ArgumentParser(description="手写 Transformer：GPT-2 文本续写")
    parser.add_argument("--prompt", default="The future of artificial intelligence is")
    parser.add_argument("--max_new_tokens", type=int, default=40)
    parser.add_argument("--check", action="store_true", help="与 HF 模型比较预测分数")
    args = parser.parse_args()
    if not args.prompt.strip():
        parser.error("--prompt 不能为空")
    if args.max_new_tokens < 0:
        parser.error("--max_new_tokens 不能为负数")

    # CPU 即可运行；安装支持 CUDA 的 PyTorch 后也会自动使用 NVIDIA GPU。
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = load_model(check=args.check).to(device)
    input_ids = tokenizer.encode(args.prompt, return_tensors="pt").to(device)
    output_ids = model.generate(input_ids, args.max_new_tokens, tokenizer.eos_token_id)

    print(f"\n运行设备：{device}")
    print(f"输入：{args.prompt}")
    print("\n完整文本：")
    print(tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True))
    print("\n新增文本：")
    new_ids = output_ids[0, input_ids.size(1):].tolist()
    print(tokenizer.decode(new_ids, skip_special_tokens=True))


if __name__ == "__main__":
    main()
