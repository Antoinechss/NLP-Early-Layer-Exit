import torch


@torch.no_grad()
def logit_lens_rows(model, tokenizer, prompt, answer, distractor=None):
    """One forward pass; returns one dict per layer (embeddings = layer 0)."""
    device = next(model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt").to(device)
    y = tokenizer.encode(str(answer), add_special_tokens=False)[0]
    y_d = tokenizer.encode(str(distractor), add_special_tokens=False)[0] if distractor is not None else None

    hs = model(**ids, output_hidden_states=True).hidden_states          # L+1 tensors [1, seq, d]
    H = torch.stack([h[0, -1] for h in hs])                              # [L+1, d], last position
    H = torch.cat([model.model.norm(H[:-1]), H[-1:]])                    # final norm except on last (already normed)
    probs = torch.softmax(model.lm_head(H).float(), dim=-1)              # [L+1, vocab], all layers at once

    top_p, top_id = probs.max(dim=-1)
    p_y = probs[:, y]
    rank = (probs > p_y[:, None]).sum(dim=-1) + 1
    p_d = probs[:, y_d] if y_d is not None else None

    top_p, top_id, p_y, rank = top_p.cpu(), top_id.cpu(), p_y.cpu(), rank.cpu()
    p_d = p_d.cpu() if p_d is not None else None
    rows = []
    for l in range(len(hs)):
        row = {"layer": l, "top1": tokenizer.decode(top_id[l]), "top1_prob": top_p[l].item(),
               "p_correct": p_y[l].item(), "rank": rank[l].item(), "correct": top_id[l].item() == y}
        if p_d is not None:
            row["p_distractor"] = p_d[l].item()
        rows.append(row)
    return rows