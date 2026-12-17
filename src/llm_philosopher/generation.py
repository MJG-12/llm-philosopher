import torch


def softmax_with_temperature(logits, temperature, dim):
    scaled_logits = logits / temperature
    return torch.softmax(scaled_logits, dim=dim)


def generate_text(model, ids, context_length, max_new_tokens, temperature=1, top_k=1, eos_id=None):

    if temperature <= 0:
        raise ValueError("Temperature must be above 0.")

    for _ in range(max_new_tokens):
        context_ids = ids[:,-context_length:]
        with torch.no_grad():
            logits = model(context_ids)

        logits = logits[ :,-1, :]

        if top_k is not None:
            top_logits, top_pos = torch.topk(logits, k=top_k)
            logits = torch.where(
                condition=logits < top_logits[:, -1],
                input=torch.tensor(float("-inf")).to(logits.device),
                other=logits
            )

        probs = softmax_with_temperature(logits, temperature, dim=-1)
        id_next = torch.multinomial(probs, num_samples=1)

        if id_next == eos_id:
            break

        ids = torch.cat([ids, id_next], dim=-1)

    return ids


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={'<|endoftext|>'})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    decoded = tokenizer.decode(token_ids.squeeze(0).tolist())
    return decoded
