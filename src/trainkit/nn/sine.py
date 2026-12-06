"""SIREN layers: the sine layer, the shared trunk and the head initialisation."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


class SineLayer(nn.Module):
    """A single sinusoidal-activation layer, ``sin(omega_0 * (W x + b))``.

    See README.md, Design notes: SineLayer.

    Attributes:
        omega_0: Frequency scaling factor applied before the sine
            activation.
        is_first: Whether this is the first layer of the SIREN network.
        in_features: Number of input features to this layer.
        linear: The underlying affine transform applied before the sine.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        is_first: bool = False,
        omega_0: float = 30.0,
    ) -> None:
        """Initialise the layer and its weights.

        Args:
            in_features: Number of input features to this layer.
            out_features: Number of output features produced by this
                layer.
            bias: Whether the underlying linear transform includes a
                learnable bias term.
            is_first: Whether this is the first layer of the SIREN
                network, which selects its initialisation bound.
            omega_0: Frequency scaling factor applied before the sine
                activation. Conventionally kept high (around 30.0) on
                the first layer only and lower on hidden layers.
        """
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear = nn.Linear(self.in_features, self.out_features, bias=self.bias)
        self.init_weights()

    def init_weights(self) -> None:
        """Initialise the layer's weights by the SIREN scheme, in place.

        See README.md, Design notes: SineLayer.
        """
        with torch.no_grad():
            if self.is_first:
                bound = 1.0 / self.in_features
            else:
                bound = np.sqrt(6.0 / self.in_features) / self.omega_0
            self.linear.weight.uniform_(-bound, bound)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the affine transform followed by the scaled sine activation.

        Args:
            x: Input tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., out_features)``, equal to
            ``sin(omega_0 * linear(x))``.
        """
        return torch.sin(self.omega_0 * self.linear(x))


def siren_backbone(
    in_features: int,
    hidden_features: int,
    hidden_layers: int,
    hidden_omega_0: float,
) -> nn.Sequential:
    """Build the SIREN trunk shared by every model: a first layer, then hidden layers.

    The first layer uses ``omega_0 = 30`` (the standard SIREN choice) and
    each of the ``hidden_layers`` that follow uses ``hidden_omega_0``. Each
    model adds its own output head.

    Args:
        in_features: Input width.
        hidden_features: Width of every layer.
        hidden_layers: Number of layers after the first.
        hidden_omega_0: Frequency scaling of the layers after the first.

    Returns:
        The trunk, mapping ``(..., in_features)`` to
        ``(..., hidden_features)``.
    """
    layers = [SineLayer(in_features, hidden_features, is_first=True, omega_0=30.0)]
    for _ in range(hidden_layers):
        layers.append(
            SineLayer(
                hidden_features, hidden_features, is_first=False, omega_0=hidden_omega_0
            )
        )
    return nn.Sequential(*layers)


def init_siren_head_(head: nn.Linear, hidden_omega_0: float) -> None:
    """Re-draw a linear output head's weight with the SIREN hidden-layer bound.

    ``weight ~ U(-b, b)`` with ``b = sqrt(6 / in_features) / hidden_omega_0``,
    in place. See README.md, Design notes: Output heads.

    Args:
        head: The output layer; its bias is left as constructed.
        hidden_omega_0: Frequency scaling of the trunk's hidden layers.
    """
    bound = math.sqrt(6.0 / head.in_features) / hidden_omega_0
    with torch.no_grad():
        head.weight.uniform_(-bound, bound)


if __name__ == "__main__":
    torch.manual_seed(0)
    trunk = siren_backbone(1, 16, hidden_layers=2, hidden_omega_0=1.0)
    head = nn.Linear(16, 4)
    init_siren_head_(head, hidden_omega_0=1.0)
    x = torch.linspace(-1.0, 1.0, 5).unsqueeze(-1)
    features = trunk(x)
    print(f"trunk {tuple(x.shape)} -> {tuple(features.shape)}; layers {len(trunk)}")
    assert features.shape == (5, 16) and len(trunk) == 3
    assert bool((features.abs() <= 1.0).all())  # sine outputs
    assert head.weight.abs().max() <= math.sqrt(6.0 / 16)
