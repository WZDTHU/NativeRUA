"""Per-token RL loss primitives (dual-clip PPO + optional TIS + Schulman KL + SFT anchor CE),
kept free of distributed state so every term can be unit-tested independently.

Covers all Stage-3 objective terms in Eq. (19) & Appendix F.2 of Native-RUA:
  - Asymmetric DAPO clipping (eps_low=0.20, eps_high=0.28)
  - Optional dual-clip ceiling for A < 0 (Ye et al., AAAI 2020; disabled when dual_clip <= 0)
  - Optional truncated importance sampling w_t = min(exp(lp_old - lp_vllm), tis_cap)
    (disabled with use_tis=False -> w_t = 1)
  - Unbiased non-negative Schulman KL (k3) penalty toward reference policy pi_ref:
        kl_t = exp(lp_ref - lp) - (lp_ref - lp) - 1
    differentiated directly when kl_beta > 0 and lp_ref is provided
  - Optional reasoning-token weighting (think_weight in (0, 1])
  - Synchronous SFT anchor cross-entropy token loss for anchor samples mixed into RL batches
"""
import torch


def ppo_token_loss(
    lp,
    lp_old,
    lp_vllm,
    A,
    eps_low=0.2,
    eps_high=0.28,
    dual_clip=3.0,
    tis_cap=2.0,
    use_tis=True,
    lp_ref=None,
    kl_beta=0.0,
    think_mask=None,
    think_weight=1.0,
):
    """Compute per-token policy-gradient + optional reference-policy Schulman KL loss.

    Args:
        lp: [T] log pi_theta(y_t | h, y_<t) (requires grad).
        lp_old: [T] log pi_old(y_t | h, y_<t) computed under round-start weights (detached).
        lp_vllm: [T] sampler logprobs recorded by vLLM (used only when use_tis=True).
        A: float turn/episode advantage (already guarded / scaled).
        eps_low, eps_high: asymmetric PPO clip bounds.
        dual_clip: dual-clip ceiling for A < 0 (<= 0 disables dual-clip, i.e., c_dual = inf).
        tis_cap: truncated importance sampling cap (used when use_tis=True and tis_cap > 0).
        use_tis: if False, sets rollout correction weight w_t = 1.
        lp_ref: optional [T] log pi_ref(y_t | h, y_<t) for Schulman k3 KL penalty.
        kl_beta: non-negative KL regularization weight beta.
        think_mask: optional [T] bool tensor (True for reasoning tokens, False for code tokens).
        think_weight: relative weight gamma_r on reasoning tokens (1.0 = uniform).

    Returns:
        (loss_tok [T], stats dict)
    """
    ratio = torch.exp(torch.clamp(lp - lp_old, -20.0, 20.0))
    pg1 = -A * ratio
    pg2 = -A * torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    l_pg = torch.maximum(pg1, pg2)
    if A < 0 and dual_clip is not None and dual_clip > 0.0:
        l_pg = torch.minimum(l_pg, torch.full_like(l_pg, -A * float(dual_clip)))

    if use_tis and lp_vllm is not None:
        raw_is = torch.exp(torch.clamp(lp_old - lp_vllm, -20.0, 20.0))
        w = torch.clamp(raw_is, max=float(tis_cap)).detach() if (tis_cap is not None and tis_cap > 0.0) else raw_is.detach()
    else:
        w = torch.ones_like(lp_old)

    l_pg = l_pg * w

    if kl_beta > 0.0 and lp_ref is not None:
        # Unbiased non-negative Schulman k3 KL estimator: E[exp(log(p_ref/p)) - log(p_ref/p) - 1]
        log_r_ref = torch.clamp(lp_ref.detach() - lp, -20.0, 20.0)
        kl_tok = torch.exp(log_r_ref) - log_r_ref - 1.0
        l_total = l_pg + float(kl_beta) * kl_tok
        kl_ref_mean = float(kl_tok.detach().mean())
        kl_loss_mean = float((float(kl_beta) * kl_tok).detach().mean())
    else:
        l_total = l_pg
        kl_ref_mean = 0.0
        kl_loss_mean = 0.0

    if think_mask is not None and think_weight != 1.0:
        tw = torch.where(think_mask, lp.new_full(lp.shape, float(think_weight)), lp.new_ones(lp.shape))
        l_total = l_total * tw
        pg_loss_mean = float((l_pg * tw).detach().mean())
    else:
        pg_loss_mean = float(l_pg.detach().mean())

    stats = {
        "clipfrac": float((pg2 > pg1).float().mean()),
        "approx_kl": float((lp_old - lp).detach().mean()),
        "kl_ref": kl_ref_mean,
        "pg_loss": pg_loss_mean,
        "kl_loss": kl_loss_mean,
        "ratio_mean": float(ratio.detach().mean()),
        "tis_mean": float(w.mean()),
    }
    return l_total, stats


def sft_anchor_token_loss(lp, think_mask=None, think_weight=1.0):
    """Per-token negative log-likelihood for synchronous SFT anchor samples mixed into RL steps."""
    nll = -lp
    if think_mask is not None and think_weight != 1.0:
        tw = torch.where(think_mask, lp.new_full(lp.shape, float(think_weight)), lp.new_ones(lp.shape))
        nll = nll * tw
    stats = {"sft_ce": float(nll.detach().mean())}
    return nll, stats
