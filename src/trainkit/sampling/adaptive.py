"""Residual-adaptive refinement of the sampling distribution."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor

from ..callbacks import Callback
from ..history import TrainingHistory
from .config import AdaptiveConfig
from .fixed import MuSampler
from .interface import Sampler
from .model import SamplingRegion


class AdaptiveSampler(Sampler, Callback):
    """Concentrate ``mu`` where the model's pointwise residual is largest.

    Draws from ``regions`` alone until the first refinement. A trainer
    callback as well as a sampler: pass it to the loader and to
    ``callbacks=[...]``. See README.md, Design notes: AdaptiveSampler.

    Attributes:
        base: Sampler over ``regions``: the background distribution and the
            source of candidate points.
        residual_fn: Pointwise residual, ``(model, mu) -> residual`` with
            ``mu`` of shape ``(n, 1)`` and ``residual`` of shape ``(n,)``.
        config: Refinement settings.
        domain: The ``(low, high)`` clamp of the jittered hot points:
            ``config.domain``, or the span of ``regions`` when that is ``None``.
    """

    def __init__(
        self,
        regions: Sequence[SamplingRegion],
        residual_fn: Callable[[torch.nn.Module, Tensor], Tensor],
        config: AdaptiveConfig | None = None,
    ) -> None:
        """Initialise the sampler with no hot points yet.

        Args:
            regions: Weighted intervals of the background mixture.
            residual_fn: Pointwise residual scored on the candidate pool, for
                example ``functools.partial(chiral_pointwise_residual,
                problem=problem)``.
            config: Refinement settings; ``AdaptiveConfig()`` if omitted.
        """
        self.base = MuSampler(regions)
        self.residual_fn = residual_fn
        self.config = config or AdaptiveConfig()
        self.domain = (
            self.base.span if self.config.domain is None else self.config.domain
        )
        self._hot: Tensor | None = None

    def sample(self, n: int) -> Tensor:
        """Draw a batch, mixing jittered hot points with background samples.

        Args:
            n: Number of values to draw.

        Returns:
            Shape ``(n, 1)``, shuffled once hot points exist.
        """
        cfg = self.config
        if self._hot is None or cfg.adaptive_fraction == 0.0:
            return self.base.sample(n)

        n_adaptive = int(round(n * cfg.adaptive_fraction))
        n_base = n - n_adaptive

        picks = torch.randint(0, self._hot.shape[0], (n_adaptive,))
        hot = self._hot[picks].unsqueeze(-1)
        hot = hot + cfg.jitter * torch.randn(n_adaptive, 1)
        hot = hot.clamp(*self.domain)

        parts = [hot]
        if n_base > 0:
            parts.append(self.base.sample(n_base))
        batch = torch.cat(parts, dim=0)
        return batch[torch.randperm(batch.shape[0])]

    def on_epoch_end(
        self,
        epoch: int,
        model: torch.nn.Module,
        history: TrainingHistory,
    ) -> None:
        """Rescore a fresh candidate pool and keep its worst points as hot points.

        Runs only when ``epoch`` is a multiple of ``config.refine_every``.

        Args:
            epoch: The 1-based epoch that just finished.
            model: The model whose residual is scored, evaluated in eval mode
                without gradients and returned to its previous mode.
            history: Unused.
        """
        del history
        cfg = self.config
        if epoch % cfg.refine_every != 0:
            return

        try:
            device = next(model.parameters()).device
        except StopIteration:  # pragma: no cover - models always have params
            device = torch.device("cpu")

        candidates = self.base.sample(cfg.candidate_pool).to(device)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            residual = self.residual_fn(model, candidates)
        model.train(was_training)

        keep = max(1, int(cfg.candidate_pool * cfg.keep_fraction))
        worst = torch.topk(residual, keep).indices
        self._hot = candidates[worst].reshape(-1).detach().cpu()


if __name__ == "__main__":
    torch.manual_seed(0)
    # A stand-in residual that grows with mu, so refinement should pull the
    # batch towards mu = 4; the clamp defaults to the regions' span, [0, 4].
    sampler = AdaptiveSampler(
        [SamplingRegion(0.0, 4.0, 1.0)],
        residual_fn=lambda _model, mu: mu.squeeze(-1) ** 2,
        config=AdaptiveConfig(refine_every=1, candidate_pool=400),
    )
    before = sampler.sample(1000).mean().item()
    sampler.on_epoch_end(1, torch.nn.Linear(1, 1), TrainingHistory())
    batch = sampler.sample(1000)
    after = batch.mean().item()
    print(f"mean mu before refinement {before:.2f}, after {after:.2f}")
    assert after > before + 0.5  # half the batch now sits near mu in [3, 4]
    assert sampler.domain == (0.0, 4.0) and batch.max() <= 4.0
