"""Decoder feedback is separate from unchanged supervised labels and masks."""
import torch


def teacher_feedback(target, fallback):
    """Use finite teacher components, keeping causal fallback values elsewhere."""
    return torch.where(torch.isfinite(target), target, fallback)
