"""Optical flow -> RGB colorization.

Extracted from ptlflow (https://github.com/hmorimitsu/ptlflow, Apache-2.0),
which itself vendors this from flowpy (MIT) and ports it to PyTorch. Only
the colorization path is kept here — see flowpy.py / flowpy_torch.py for
the original license headers. None of ptlflow's optical flow models are
needed for this; this is purely a visualization helper.
"""

from typing import Optional, Union

import numpy as np
import torch

from . import flowpy, flowpy_torch


def flow_to_rgb(
    flow: Union[np.ndarray, torch.Tensor],
    flow_max_radius: Optional[Union[float, torch.Tensor]] = None,
    background: str = "bright",
    custom_colorwheel=None,
) -> Union[np.ndarray, torch.Tensor]:
    """Convert flows to RGB images.

    The input can be either numpy or torch tensors. This function is just a wrapper for flowpy and flowpy_torch.

    Parameters
    ----------
    flow : np.ndarray or torch.Tensor
        If flow is a numpy array, then it must have 3 dimensions HWC (Height, Width, Channels) - notice it is channels last.
        If it is a torch tensor, then it has at least 3 dimensions in the ...CHW (..., Channels, Height, Width) layout,
        where ... represents any number of dimensions.
        Channel 0 should be the x-displacement.
        Channel 1 should be the y-displacement.
    flow_max_radius : float or torch.Tensor, optional
        Set the radius that gives the maximum color intensity, useful for comparing different flows.
        Default: The normalization is based on the input flow maximum radius per batch element.
    background : str, default 'bright'
        States if zero-valued flow should look 'bright' or 'dark'.
    custom_colorwheel : np.ndarray or torch.Tensor
        Use a custom colorwheel for specific hue transition lengths. By default, the default transition lengths are used.

    Returns
    -------
    np.ndarray or torch.Tensor
        The RGB image representing the flow. It keeps the same dimensions and type as the input.
    """
    if isinstance(flow, np.ndarray):
        return flowpy.flow_to_rgb_batch(
            flow, flow_max_radius, background, custom_colorwheel
        )
    return flowpy_torch.flow_to_rgb(
        flow, flow_max_radius, background, custom_colorwheel
    )
