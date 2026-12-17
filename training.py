import torch
import torch.nn as nn
import torch.nn.functional as f
import matplotlib.pyplot as plt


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

def batch_loss(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    loss = f.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss

def loader_loss(data_loader, model, device, num_batches=None):
    total_loss = 0
    if len(data_loader)==0:
        return float("nan")
    elif num_batches == None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches: 
            loss = batch_loss(input_batch, target_batch, model, device) 
            total_loss += loss.item()
        else:
            break

    return total_loss / num_batches

def train_model(model, train_loader, val_loader,
                optimizer, device, num_epochs,
                eval_freq, eval_batches, start_context, tokenizer):

    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0

    model.train()
    for epoch in range(num_epochs):
        
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = batch_loss(x, y, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += x.numel()
          
        if (epoch + 1) % eval_freq == 0:
            train_loss, val_loss = evaluate_model(
                model, train_loader, val_loader, device, eval_batches)
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            track_tokens_seen.append(tokens_seen)
            print(f"Ep {epoch+1}: "
                f"Train loss {train_loss:.3f}, "
                f"Val loss {val_loss:.3f}"
            )

        generate_and_print_sample(
            model, tokenizer, device, start_context
        )

    return train_losses, val_losses, track_tokens_seen


def evaluate_model(model, train_loader, val_loader, device, num_batches):
    model.eval()
    with torch.no_grad():
        train_loss = loader_loss(
            train_loader, model, device, num_batches
        )
        val_loss = loader_loss(
            val_loader, model, device, num_batches
        )

    model.train()
    return train_loss, val_loss

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        generated_ids = generate_text(
            model=model, ids=encoded,
            max_new_tokens=50, context_length=model.cfg["context_length"]
        )

    text = token_ids_to_text(generated_ids, tokenizer)
    print(text)
    model.train()

def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(5, 3))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(
    epochs_seen, val_losses, linestyle="-.", label="Validation loss"
    )
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")
    fig.tight_layout()
    plt.show()


