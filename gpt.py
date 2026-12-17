import torch
import torch.nn as nn
from config import GPT_CONFIG_124M


class CausalAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout_rate, qkv_bias=False):
        super().__init__()
        self.query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.dropout = nn.Dropout(dropout_rate)
        self.register_buffer('mask',
                                torch.triu(
                                    torch.ones(context_length, context_length), diagonal=1
                                )
                            )
        
    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.key(x)
        queries = self.query(x)
        values = self.value(x)
        attn_scores = queries @ keys.transpose(1,2)
        attn_scores.masked_fill_(
            self.mask.bool()[:num_tokens, :num_tokens], -torch.inf
        )
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1]**0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)
        return attn_weights @ values


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, n_heads, dropout_rate, qkv_bias=False):
        super().__init__()

        assert(d_out % n_heads == 0), "d_out must be divisible by num_heads"

        self.d_out = d_out
        self.n_heads = n_heads
        self.head_dim = d_out // n_heads
        self.query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out, bias=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.register_buffer(
            "mask",
            torch.triu(
                torch.ones(context_length, context_length),
                diagonal= 1
            )
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        queries = self.query(x)
        keys = self.key(x)
        values = self.value(x)

        queries = queries.view(b, num_tokens, self.n_heads, self.head_dim)
        keys = keys.view(b, num_tokens, self.n_heads, self.head_dim)
        values = values.view(b, num_tokens, self.n_heads, self.head_dim)

        queries = queries.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        masked_attn_scores = attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(masked_attn_scores / keys.shape[-1]**0.5, dim=-1)

        attn_weights = self.dropout(attn_weights)
        context_vecs = (attn_weights @ values).transpose(1, 2)

        context_vecs = context_vecs.contiguous().view(
            b, num_tokens, self.d_out
        )
        
        context_vecs = self.out_proj(context_vecs)
        return context_vecs


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mha = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"], 
            context_length=cfg["context_length"], 
            n_heads=cfg["n_heads"],
            dropout_rate=cfg["mha_drop_rate"],  
            qkv_bias=cfg["qkv_bias"]
            )
        self.ffn = FeedForward(cfg)
        self.layer_norm1 = LayerNorm(cfg["emb_dim"])
        self.layer_norm2 = LayerNorm(cfg["emb_dim"])
        self.dropout = nn.Dropout(cfg["trf_drop_rate"])
        
    def forward(self, x):

        out = self.layer_norm1(x)
        out = self.mha(out)
        out = self.dropout(out)
        x = out + x

        out = self.layer_norm2(x)
        out = self.ffn(out)
        out = self.dropout(out)

        return out + x

class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return x * self.scale + self.shift
    

class GELU(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (
            1 + torch.tanh(
                torch.sqrt(torch.tensor(2 / torch.pi)) * 
                (x + 0.044715 * torch.pow(x, 3))
            )
        )


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(cfg["emb_dim"] * 4, cfg["emb_dim"])
        )

    def forward(self, x):
        return self.layers(x)


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_embeddings = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.embedding_dropout = nn.Dropout(cfg["emb_drop_rate"])
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(cfg)
             for _ in range(cfg["n_blocks"])]
        )
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(
            cfg["emb_dim"], cfg["vocab_size"], bias=False
            )


    def forward(self, input_ids):
        batch_size, seq_length = input_ids.shape
        tok_embeddings = self.tok_embeddings(input_ids)
        pos_embeddings = self.pos_embeddings(
            torch.arange(seq_length, device=input_ids.device)
        )
        x = tok_embeddings + pos_embeddings
        x = self.embedding_dropout(x)
        x = self.transformer_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
