"""Pointer-style RNN encoder-decoder for video moment retrieval.

The encoder reads the clips in order; the decoder then "points" at clip positions one step at
a time, emitting [start1, end1, start2, end2, ..., STOP] (clip indices, end inclusive).

Shapes: B = batch, T = max clips in batch (<= 75), Dv = 2816 video dims, Dq = 512 query dims.
Position T in the pointer distribution is the STOP vector.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class PointerRNN(nn.Module):
    def __init__(self, v_dim=2816, q_dim=512, d=256, enc_hidden=256, dec_hidden=512,
                 attn_dim=256, dropout=0.1):
        super().__init__()
        h_dim = 2 * enc_hidden  # bidirectional encoder output
        assert dec_hidden == h_dim, "s_0 = mean(h_t) is used directly, so dims must match"
        # 1. project clips and query into d dims
        self.clip_proj = nn.Sequential(nn.Linear(v_dim, d), nn.LayerNorm(d), nn.Dropout(dropout))
        self.query_proj = nn.Sequential(nn.Linear(q_dim, d), nn.LayerNorm(d), nn.Dropout(dropout))
        # 3. encoder over the fused [c_t ; q ; c_t * q] sequence
        self.encoder = nn.GRU(3 * d, enc_hidden, num_layers=1, batch_first=True,
                              bidirectional=True)
        self.stop = nn.Parameter(torch.randn(h_dim) * 0.02)   # extra pointer position
        self.start = nn.Parameter(torch.randn(h_dim) * 0.02)  # first decoder input
        # 4. decoder
        self.decoder = nn.GRUCell(h_dim, dec_hidden)
        # 5. Bahdanau pointer: score_j = v^T tanh(W1 h_j + W2 s_k)
        self.w1 = nn.Linear(h_dim, attn_dim, bias=False)
        self.w2 = nn.Linear(dec_hidden, attn_dim, bias=True)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def encode(self, clips, query, lengths):
        """clips (B,T,Dv), query (B,Dq), lengths (B,) -> memory (B,T+1,H), mask (B,T+1), s_0."""
        B, T, _ = clips.shape
        c = self.clip_proj(clips)
        q = self.query_proj(query).unsqueeze(1).expand(-1, T, -1)
        x = torch.cat([c, q, c * q], dim=-1)  # 2. fused input
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.encoder(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=T)  # padding -> zeros
        valid = torch.arange(T, device=clips.device)[None] < lengths[:, None]  # (B,T)
        s0 = (h * valid[..., None]).sum(1) / lengths[:, None].to(h.dtype)  # mean of unpadded
        memory = torch.cat([h, self.stop.expand(B, 1, -1)], dim=1)       # (B,T+1,H)
        mask = torch.cat([valid, torch.ones(B, 1, dtype=torch.bool, device=h.device)], dim=1)
        return memory, mask, s0

    def pointer_logits(self, memory_keys, s, mask):
        """Attention scores over every clip position plus STOP; padding gets -inf."""
        scores = self.v(torch.tanh(memory_keys + self.w2(s)[:, None])).squeeze(-1)  # (B,T+1)
        return scores.masked_fill(~mask, float("-inf"))

    def forward(self, clips, query, lengths, targets):
        """Teacher-forced pass. targets (B,K) of pointer indices, padded with -100.
        Returns logits (B,K,T+1)."""
        memory, mask, s = self.encode(clips, query, lengths)
        keys = self.w1(memory)
        B, K = targets.shape
        inp = self.start.expand(B, -1)
        out = []
        for k in range(K):
            s = self.decoder(inp, s)
            out.append(self.pointer_logits(keys, s, mask))
            # next input = encoder state of the ground-truth position (STOP/pad -> any valid one)
            idx = targets[:, k].clamp(min=0)
            inp = memory[torch.arange(B, device=memory.device), idx]
        return torch.stack(out, dim=1)

    @torch.no_grad()
    def decode(self, clips, query, lengths, max_steps=10):
        """Greedy decoding with structural constraints.

        Even steps choose a start (or STOP); start must be > previous end. STOP is not allowed
        at the first step, since every query has at least one moment.
        Odd steps choose an end, which must be >= the start just chosen (STOP not allowed).
        Returns, per example, a list of (start_idx, end_idx, P(start) * P(end)).
        """
        dev = clips.device
        memory, mask, s = self.encode(clips, query, lengths)
        keys = self.w1(memory)
        B, T1, _ = memory.shape
        stop_idx = T1 - 1
        pos = torch.arange(T1, device=dev)[None]  # (1,T+1)
        inp = self.start.expand(B, -1)
        prev_end = torch.full((B,), -1, dtype=torch.long, device=dev)
        cur_start = torch.zeros(B, dtype=torch.long, device=dev)
        p_start, start_l = [0.0] * B, [0] * B
        done = [False] * B
        windows = [[] for _ in range(B)]
        for k in range(max_steps):
            s = self.decoder(inp, s)
            logits = self.pointer_logits(keys, s, mask)
            probs = torch.softmax(logits, dim=-1)  # model's own distribution, used for scores
            if k % 2 == 0:  # start step: clips after the previous end, or STOP (not at k=0)
                allowed = mask & (pos > prev_end[:, None]) & (pos < stop_idx)
                if k > 0:
                    allowed |= pos == stop_idx
            else:           # end step: clips at or after the start, never STOP
                allowed = mask & (pos >= cur_start[:, None]) & (pos < stop_idx)
            choice = logits.masked_fill(~allowed, float("-inf")).argmax(-1)
            p = probs.gather(1, choice[:, None]).squeeze(1)
            choice_l, p_l = choice.tolist(), p.tolist()  # one device->host copy per step
            for b in range(B):
                if done[b]:
                    continue
                c = choice_l[b]
                if k % 2 == 0:
                    if c == stop_idx:
                        done[b] = True
                    else:
                        p_start[b], start_l[b] = p_l[b], c
                else:
                    windows[b].append((start_l[b], c, p_start[b] * p_l[b]))
            if k % 2 == 0:
                cur_start = choice
            else:
                prev_end = torch.where(choice < stop_idx, choice, prev_end)
            if all(done):
                break
            inp = memory[torch.arange(B, device=dev), choice]
        return windows

    @torch.no_grad()
    def first_window_proposals(self, clips, query, lengths, n_starts=10, n_ends=2):
        """Alternative first windows: the n_starts most likely starts at step 0, and for each,
        the n_ends most likely ends (end >= start) at step 1, scored P(start) * P(end).
        Returns, per example, a list of (start_idx, end_idx, score)."""
        dev = clips.device
        memory, mask, s0 = self.encode(clips, query, lengths)
        keys = self.w1(memory)
        B, T1, _ = memory.shape
        stop_idx = T1 - 1
        pos = torch.arange(T1, device=dev)[None]
        rows = torch.arange(B, device=dev)
        s1 = self.decoder(self.start.expand(B, -1), s0)
        logits0 = self.pointer_logits(keys, s1, mask)
        probs0 = torch.softmax(logits0, dim=-1)
        start_logits = logits0.masked_fill(pos == stop_idx, float("-inf"))
        top_starts = start_logits.topk(min(n_starts, T1 - 1), dim=-1).indices  # (B,M)
        out = [[] for _ in range(B)]
        for m in range(top_starts.shape[1]):
            st = top_starts[:, m]
            s2 = self.decoder(memory[rows, st], s1)
            logits1 = self.pointer_logits(keys, s2, mask)
            probs1 = torch.softmax(logits1, dim=-1)
            allowed = mask & (pos >= st[:, None]) & (pos < stop_idx)
            end_logits = logits1.masked_fill(~allowed, float("-inf"))
            top = end_logits.topk(min(n_ends, T1 - 1), dim=-1)
            p_st = probs0[rows, st]
            p_ed = probs1.gather(1, top.indices)
            valid = torch.isfinite(top.values) & mask[rows, st][:, None]  # drop padded picks
            for b, (st_b, eds, ps, pe, ok) in enumerate(zip(
                    st.tolist(), top.indices.tolist(), p_st.tolist(), p_ed.tolist(),
                    valid.tolist())):
                out[b] += [(st_b, e, ps * p) for e, p, v in zip(eds, pe, ok) if v]
        return out
