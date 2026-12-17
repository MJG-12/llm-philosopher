import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        mean_square = torch.pow(x, 2).mean(dim=-1, keepdim=True)
        root_mean_square = torch.sqrt(self.eps + mean_square)
        x = x / root_mean_square
        return  x * self.scale


class SiLU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


class SwiGLU_FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.linear1 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.linear2 = nn.Linear(cfg["emb_dim"], cfg["hidden_dim"], bias=False)
        self.linear3 = nn.Linear(cfg["hidden_dim"], cfg["emb_dim"], bias=False)
        self.SiLU = SiLU()

    def forward(self, x):
        x = self.SiLU(self.linear1(x)) * self.linear2(x)
        return self.linear3(x)


def compute_rope_params(head_dim, context_length, base = 10_000):
    assert head_dim % 2 == 0,  "Head dimension needs to be even"
    freq = 1 / base ** (torch.arange(0, head_dim, 2) / head_dim)
    positions = torch.arange(context_length)

    angles = torch.outer(positions, freq)
    angles = torch.cat([angles, angles], dim=-1)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    batch_size, num_heads, seq_len, head_dim = x.shape

    x1 = x[..., :head_dim//2]
    x2 = x[...,head_dim//2: ]
    cos = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    x_rot90 = torch.cat([-x2, x1], dim=-1)
    return x * cos + x_rot90 * sin 


class GroupedQueryAttention(nn.Module):
    def __init__(self, d_in, d_out, n_heads, n_kv_heads):
        super().__init__()
        assert(d_out % n_heads == 0), "d_out must be divisible by num_heads"
        assert(n_heads % n_kv_heads == 0), "d_out must be divisible by num_heads"

        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_out // n_heads
        
        kv_out = n_kv_heads * self.head_dim
        self.query = nn.Linear(d_in, d_out, bias=False)
        self.key = nn.Linear(d_in, kv_out, bias=False)
        self.value = nn.Linear(d_in, kv_out, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

        self.out_proj = nn.Linear(d_out, d_out, bias=False)

    def forward(self, x, cos, sin, mask):
        b, num_tokens, d_in = x.shape
        queries = self.query(x)
        keys = self.key(x)
        values = self.value(x)

        queries = queries.view(b, num_tokens, self.n_heads, self.head_dim).transpose(1, 2)

        keys = keys.view(b, num_tokens, self.n_kv_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.n_kv_heads, self.head_dim).transpose(1, 2)

        queries = self.q_norm(queries)
        keys = self.k_norm(keys)

        rotated_queries = apply_rope(queries, cos, sin)
        rotated_keys = apply_rope(keys, cos, sin)

        rotated_keys = rotated_keys.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)
        values = values.repeat_interleave(self.n_heads // self.n_kv_heads, dim=1)

        attention_scores = rotated_queries @ rotated_keys.transpose(-2, -1)
        attention_scores.masked_fill_(mask, -torch.inf)

        attention_weights = torch.softmax(
            attention_scores / keys.shape[-1]**0.5, dim=-1)
        
        context_vectors = (attention_weights @ values).transpose(1, 2)
        context_vectors = context_vectors.flatten(2) 
        context_vectors = self.out_proj(context_vectors)
        return context_vectors


class QwenTransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gqa = GroupedQueryAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            n_heads=cfg["n_heads"],
            n_kv_heads=cfg["n_kv_heads"]
            )
        self.ffn = SwiGLU_FeedForward(cfg)
        self.rms_norm1 = RMSNorm(cfg["emb_dim"])
        self.rms_norm2 = RMSNorm(cfg["emb_dim"])
        
    def forward(self, x, cos, sin, mask):
        out = self.rms_norm1(x)
        out = self.gqa(out, cos, sin, mask)
        x = out + x

        out = self.rms_norm2(x)
        out = self.ffn(out)
        return out + x


class QwenModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.transformer_blocks = nn.ModuleList(
            [QwenTransformerBlock(cfg)
             for _ in range(cfg["n_blocks"])]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
            )
        cos, sin = compute_rope_params(head_dim = cfg["emb_dim"] // cfg["n_heads"], 
                                       context_length = cfg["context_length"], 
                                       base = cfg["rope_base"])
        self.register_buffer("cos",cos, persistent=False)
        self.register_buffer("sin",sin, persistent=False)
        self.register_buffer("mask",
                             torch.triu(
                                torch.ones(
                                    cfg["context_length"], cfg["context_length"],  dtype=torch.bool
                                    ),
                                diagonal=1
                                ),
                            persistent=False
                            )
    
    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape
        x = self.tok_embeddings(input_ids)
        mask = self.mask[:seq_length, :seq_length]
        for block in self.transformer_blocks:
            x = block(x, self.cos, self.sin, mask)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits