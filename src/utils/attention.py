import torch

def get_important_tokens(inputs, attentions, tokenizer, top_k=10):
    # Use last layer attention
    last_attention = attentions[-1][0]  # (heads, seq, seq)

    # Average heads
    avg_attention = last_attention.mean(dim=0)  # (seq, seq)

    # CLS attention to all tokens
    cls_attention = avg_attention[0]

    scores = cls_attention.detach().numpy()

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    token_scores = list(zip(tokens, scores))

    # Sort by importance
    token_scores = sorted(token_scores, key=lambda x: x[1], reverse=True)

    return token_scores[:top_k]