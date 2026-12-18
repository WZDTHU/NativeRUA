#!/usr/bin/env python3
"""Modified Wasserstein Number Token Loss (nanoAstra, arXiv:2611.29338 Sec. 2.2 Eqs. 2-3).

Computes decimal-place-weighted digit Wasserstein-1 (L1) regression loss plus explicit
sign-flip sigmoid penalty directly on LM head logits inside the existing chunked CE pass
(zero extra matmul, zero extra VRAM):

  l_nu^digit = sum_{j in D_nu} (10^{e_j} / T_nu) * sum_{v=0}^9 p_tilde_j(v) * |v - d_j|
  l_nu^sign  = (2 * |y_nu| / T_nu) * sigmoid(z_flip - z_true)
  l_s^num    = (1 / |N_s|) * sum_{nu in N_s} (l_nu^digit + l_nu^sign)

Designed for Qwen3.5-9B's single-digit BPE vocabulary ('0'..'9' -> 10 single-digit tokens),
and skips identifier suffixes (e.g. `m1`, `b2`, `c02`) so only true numeric literals in
executable Python code receive numerical regression supervision.
"""
from __future__ import annotations

import re
import torch
import torch.nn.functional as F

_NON_IDENT_SIGN_PREFIX = re.compile(r"^[^A-Za-z0-9_]*[+-]$")


class NumberTokenSpec:
    """Tokenizer-specific digit IDs and sign-flip lookup table."""

    def __init__(self, tokenizer) -> None:
        vocab: dict[str, int] = tokenizer.get_vocab()
        self.id_to_str: dict[int, str] = {}
        self.digit_ids: list[int] = []
        self.id_to_digit: dict[int, int] = {}

        for d in range(10):
            ids = tokenizer.encode(str(d), add_special_tokens=False)
            assert len(ids) == 1, f"Expected single-token digit for {d!r}, got {ids}"
            tid = int(ids[0])
            self.digit_ids.append(tid)
            self.id_to_digit[tid] = d
            self.id_to_str[tid] = str(d)

        dot_ids = tokenizer.encode(".", add_special_tokens=False)
        assert len(dot_ids) == 1, f"Expected single-token '.', got {dot_ids}"
        self.dot_id = int(dot_ids[0])

        # Build sign-bearing token flip map from vocabulary (e.g., '+'<->'-', 'Ġ+'<->'Ġ-', '(+'<->'(-', ',+'<->',-')
        self.sign_flip_map: dict[int, int] = {}
        self.sign_char_map: dict[int, str] = {}
        for tok_str, tid in vocab.items():
            decoded = tokenizer.convert_tokens_to_string([tok_str])
            if not decoded:
                continue
            if decoded[-1] in ("+", "-") and _NON_IDENT_SIGN_PREFIX.match(decoded):
                self.sign_char_map[int(tid)] = decoded[-1]
                opp_raw = tok_str[:-1] + ("-" if tok_str[-1] == "+" else "+")
                if opp_raw in vocab:
                    self.sign_flip_map[int(tid)] = int(vocab[opp_raw])

        self._tokenizer = tokenizer
        self._dec_cache: dict[int, str] = {}

    def decode_token(self, tid: int) -> str:
        s = self._dec_cache.get(tid)
        if s is None:
            s = self._tokenizer.decode([tid], skip_special_tokens=False)
            self._dec_cache[tid] = s
        return s

    def build_sample_tensors(
        self,
        y_ids: list[int],
        code_mask: list[bool] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Parse numeric literals in `y_ids` and return per-token (dw, dd, sw, sf, num_count).

        Args:
            y_ids: Supervised target token IDs of length L (same indexing as `y` in `_head_ce`).
            code_mask: Optional boolean mask of length L; when provided, only parses numeric
                literals whose tokens all have `code_mask[i] == True` (executable code only).
        """
        L = len(y_ids)
        dw = [0.0] * L
        dd = [0] * L
        sw = [0.0] * L
        sf = [0] * L

        # Parse all standalone numeric literals: [optional sign] digits [optional '.' digits]
        literals: list[tuple[int | None, list[tuple[int, int, int]], float, float]] = []
        i = 0
        while i < L:
            if code_mask is not None and not code_mask[i]:
                i += 1
                continue

            # Check optional sign token right before a digit
            sign_pos: int | None = None
            cur = i
            if y_ids[cur] in self.sign_char_map:
                if cur + 1 < L and y_ids[cur + 1] in self.id_to_digit:
                    if code_mask is None or code_mask[cur + 1]:
                        sign_pos = cur
                        cur += 1
                if sign_pos is None:
                    i += 1
                    continue
            elif y_ids[cur] not in self.id_to_digit:
                i += 1
                continue

            # Guard against identifier suffixes like `m1`, `b2`, `c02`, `x_1`, `t10`
            start_pos = sign_pos if sign_pos is not None else cur
            if sign_pos is None and start_pos > 0:
                prev_txt = self.decode_token(y_ids[start_pos - 1])
                if prev_txt and (prev_txt[-1].isalnum() or prev_txt[-1] == "_"):
                    # Advance past entire digit run
                    while cur < L and y_ids[cur] in self.id_to_digit:
                        cur += 1
                    i = cur
                    continue

            # Collect integer digits
            int_digits: list[tuple[int, int]] = []
            while cur < L and y_ids[cur] in self.id_to_digit and (code_mask is None or code_mask[cur]):
                int_digits.append((cur, self.id_to_digit[y_ids[cur]]))
                cur += 1
            if not int_digits:
                i += 1
                continue

            # Collect optional fractional part: '.' followed by >=1 digit
            frac_digits: list[tuple[int, int]] = []
            if (
                cur + 1 < L
                and y_ids[cur] == self.dot_id
                and y_ids[cur + 1] in self.id_to_digit
                and (code_mask is None or (code_mask[cur] and code_mask[cur + 1]))
            ):
                cur += 1  # consume '.'
                while cur < L and y_ids[cur] in self.id_to_digit and (code_mask is None or code_mask[cur]):
                    frac_digits.append((cur, self.id_to_digit[y_ids[cur]]))
                    cur += 1

            # Skip scientific-notation/hex/identifier tails like `1e-5` or `0x10` or `3d`
            if cur < L:
                nxt_txt = self.decode_token(y_ids[cur])
                if nxt_txt and (nxt_txt[0].isalpha() or nxt_txt[0] == "_"):
                    i = cur
                    continue

            # Assign decimal exponents e_j
            n_int = len(int_digits)
            entries: list[tuple[int, int, int]] = []
            t_nu = 0.0
            abs_val = 0.0
            for k, (pos, dig) in enumerate(int_digits):
                ej = n_int - 1 - k
                place = 10.0 ** ej
                entries.append((pos, dig, ej))
                t_nu += place
                abs_val += dig * place
            for k, (pos, dig) in enumerate(frac_digits):
                ej = -(k + 1)
                place = 10.0 ** ej
                entries.append((pos, dig, ej))
                t_nu += place
                abs_val += dig * place

            # Guard against degenerate huge integers (e.g. timestamps/hashes > 8 integer digits)
            if n_int <= 8 and t_nu > 0.0:
                literals.append((sign_pos, entries, t_nu, abs_val))
            i = cur

        n_lit = len(literals)
        if n_lit > 0:
            inv_n = 1.0 / float(n_lit)
            for sign_pos, entries, t_nu, abs_val in literals:
                for pos, dig, ej in entries:
                    dw[pos] = ((10.0 ** ej) / t_nu) * inv_n
                    dd[pos] = dig
                if sign_pos is not None and abs_val > 0.0:
                    flip_id = self.sign_flip_map.get(y_ids[sign_pos])
                    if flip_id is not None:
                        sw[sign_pos] = (2.0 * abs_val / t_nu) * inv_n
                        sf[sign_pos] = flip_id

        return (
            torch.tensor(dw, dtype=torch.float32),
            torch.tensor(dd, dtype=torch.long),
            torch.tensor(sw, dtype=torch.float32),
            torch.tensor(sf, dtype=torch.long),
            n_lit,
        )


def compute_chunk_number_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    dw: torch.Tensor,
    dd: torch.Tensor,
    sw: torch.Tensor,
    sf: torch.Tensor,
    digit_ids_t: torch.Tensor,
    digit_vals_t: torch.Tensor,
) -> torch.Tensor:
    """Differentiable Modified Wasserstein Number Token Loss on a single logits chunk [C, V]."""
    out = logits.new_zeros((), dtype=torch.float32)

    d_mask = dw > 0.0
    if d_mask.any():
        d_logits = logits[d_mask].index_select(-1, digit_ids_t)  # [K, 10]
        p_tilde = F.softmax(d_logits, dim=-1)
        dist_mat = (digit_vals_t.unsqueeze(0) - dd[d_mask].unsqueeze(1).to(logits.dtype)).abs()
        out = out + (dw[d_mask] * (p_tilde * dist_mat).sum(dim=-1)).sum()

    s_mask = sw > 0.0
    if s_mask.any():
        s_logits = logits[s_mask]
        z_true = s_logits.gather(-1, y[s_mask].unsqueeze(1)).squeeze(1)
        z_flip = s_logits.gather(-1, sf[s_mask].unsqueeze(1)).squeeze(1)
        out = out + (sw[s_mask] * torch.sigmoid(z_flip - z_true)).sum()

    return out
