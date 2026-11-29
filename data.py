import urllib.request
import re
import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


FILE_PATH = "data/the-verdict.txt"


def download_data(file_path):
    url = ("https://raw.githubusercontent.com/rasbt/"
    "LLMs-from-scratch/main/ch02/01_main-chapter-code/"
    "the-verdict.txt")

    Path(file_path).parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, file_path)

def read_data(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
      raw_text = f.read()
    return raw_text


class SimpleTokenizerV2:
    def __init__(self, vocab_source):
        self.token_to_id = self._create_vocabulary(vocab_source)
        self.id_to_token = {integer:token for token, integer in self.token_to_id.items()}

    def encode(self, text):
        preprocessed = self._text_to_tokens(text)
        preprocessed = [
                            item if item in self.token_to_id else "<|unk|>" 
                            for item in preprocessed
                        ]
        ids = [self.token_to_id[token] for token in preprocessed]
        return ids

    def decode(self, ids):
        text = " ".join([self.id_to_token[id] for id in ids])
        text = re.sub(r'\s+([,.:;?!"()\'])', r'\1', text)
        return text

    def _text_to_tokens(self, raw_text):
        preprocessed = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
        preprocessed = [item.strip() for item in preprocessed if item.strip()]
        return preprocessed

    def _create_vocabulary(self, raw_text):
        preprocessed = self._text_to_tokens(raw_text)
        all_tokens = sorted(set(preprocessed))
        all_tokens.extend(["<|endoftext|>", "<|unk|>"])
        vocab = {token:integer for integer, token in enumerate(all_tokens)}
        return vocab


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt)
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i: i + max_length]
            target_chunk = token_ids[i + 1: i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):

    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
        )
    
    return dataloader


# download_data(FILE_PATH)
# raw_text =  read_data(FILE_PATH)

# max_length = 4 
# dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=max_length,
#                          stride=max_length, shuffle=False)

# data_iter = iter(dataloader)
# inputs, targets = next(data_iter)


# vocab_size = 50257
# output_dim = 256
# token_embedding_layer = torch.nn.Embedding(vocab_size, output_dim)

# token_embeddings = token_embedding_layer(inputs)

# context_length = max_length
# pos_embedding_layer = torch.nn.Embedding(context_length, output_dim)
# pos_embeddings = pos_embedding_layer(torch.arange(context_length))

# embeddings = token_embeddings + pos_embeddings
