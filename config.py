FILE_PATH = "data/the-verdict.txt"

GPT_CONFIG_124M = {
    "vocab_size": 50257, # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768, # Embedding dimension
    "n_heads": 12, # Number of attention heads
    "n_blocks": 12, # Number of transformer blocks
    "emb_drop_rate": 0.1, 
    "trf_drop_rate": 0.1, 
    "mha_drop_rate": 0.1,
    "qkv_bias": False # Query-Key-Value bias
}


QWEN_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "hidden_dim": 2048,
    "rope_base": 10_000,
    "n_heads": 12,
    "n_kv_heads": 4, 
    "n_blocks": 12, 
    
}
