"""
FSDP2 minimal example — parameterised + gradient-checkpointed.

Usage:
    torchrun --standalone --nproc_per_node=2 fsdp2_basic.py \
        --n_layers 6 --dim 512 --n_heads 8 --vocab_size 32000 \
        --max_seq_len 512 --batch_size 2 --seq_len 512

Env (recommended):
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"""
import argparse
import os
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed._composable.fsdp import fully_shard, MixedPrecisionPolicy
from torch.utils.checkpoint import checkpoint


class TransformerBlock(nn.Module):
    def __init__(self, dim, n_heads, dropout_p=0.0):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_out = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout_p)

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        qkv = self.qkv(x)
        B, T, _ = x.shape
        head_dim = self.dim // self.n_heads
        qkv = qkv.reshape(B, T, 3, self.n_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, T, self.dim)
        x = self.attn_out(out)
        x = self.dropout(x)
        x = x + residual

        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = self.dropout(x)
        x = x + residual
        return x


class Transformer(nn.Module):
    def __init__(self, n_layers, vocab_size, n_heads, dim, max_seq_len, dropout_p=0.0,
                 use_checkpoint=True):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.use_checkpoint = use_checkpoint

        self.token_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq_len, dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(dim=dim, n_heads=n_heads, dropout_p=dropout_p)
            for _ in range(n_layers)
        ])
        self.ln_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.max_seq_len, f"seq_len {T} > max_seq_len {self.max_seq_len}"
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for block in self.blocks:
            if self.use_checkpoint:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        x = self.ln_out(x)
        return self.head(x)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--n_layers",     type=int,   default=6)
    p.add_argument("--vocab_size",   type=int,   default=32000)
    p.add_argument("--n_heads",      type=int,   default=8)
    p.add_argument("--dim",          type=int,   default=512)
    p.add_argument("--max_seq_len",  type=int,   default=512)
    p.add_argument("--batch_size",   type=int,   default=2)
    p.add_argument("--seq_len",      type=int,   default=512)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--dropout_p",    type=float, default=0.0)
    p.add_argument("--no_checkpoint", action="store_true",
                   help="disable gradient checkpointing")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(42)

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # ---- build model ----
    model = Transformer(
        n_layers=args.n_layers,
        vocab_size=args.vocab_size,
        n_heads=args.n_heads,
        dim=args.dim,
        max_seq_len=args.max_seq_len,
        dropout_p=args.dropout_p,
        use_checkpoint=not args.no_checkpoint,
    ).cuda()

    # ---- FSDP2 ----
    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        cast_forward_inputs=True,
    )
    fsdp_cfg = {"mp_policy": mp_policy}
    for module in model.modules():
        if isinstance(module, TransformerBlock):
            fully_shard(module, **fsdp_cfg)
    fully_shard(model, **fsdp_cfg)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)

    inp = torch.randint(0, args.vocab_size,
                        (args.batch_size, args.seq_len), device="cuda")

    # Peak memory report *before* forward
    torch.cuda.synchronize()
    dist.barrier()
    if dist.get_rank() == 0:
        print(f"[cfg] layers={args.n_layers} dim={args.dim} heads={args.n_heads} "
              f"seq={args.seq_len} batch={args.batch_size} "
              f"ckpt={not args.no_checkpoint}")
        print(f"[mem] after model build: "
              f"{torch.cuda.memory_allocated()/2**30:.2f} GiB allocated")

    # ---- forward / backward / step ----
    logits = model(inp)
    loss = logits.float().mean()          # keeps loss out of bf16 for stability
    loss.backward()
    optim.step()
    optim.zero_grad(set_to_none=True)

    torch.cuda.synchronize()
    if dist.get_rank() == 0:
        print(f"[mem] peak after step: "
              f"{torch.cuda.max_memory_allocated()/2**30:.2f} GiB")
        print("FSDP2 training step completed successfully!")


if __name__ == "__main__":
    dist.init_process_group(backend="nccl")
    try:
        main()
    finally:
        dist.destroy_process_group()