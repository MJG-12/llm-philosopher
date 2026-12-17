FILE_PATH = "data/the-verdict.txt"

GPT_CONFIG_124M = {
    "vocab_size": 50257, # Vocabulary size
    "context_length": 1024, # Context length
    "emb_dim": 768, # Embedding dimension
    "n_heads": 12, # Number of attention heads
    "n_blocks": 12, # Number of layers
    "emb_drop_rate": 0.1, # Dropout rate
    "trf_drop_rate": 0.1, # Dropout rate
    "mha_drop_rate": 0.1, # Dropout rate
    "qkv_bias": False # Query-Key-Value bias
}
