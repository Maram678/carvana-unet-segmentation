"""Dice and IoU for binary masks, computed separately for every image in a batch."""

import torch

# Keeps the ratio defined when both masks are empty; that case scores 1.
EPS = 1e-8


def logits_to_mask(logits, threshold=0.5):
    """Turn raw model outputs into a boolean mask: sigmoid probability above the threshold."""
    return torch.sigmoid(logits) > threshold


def _overlap(prediction, target):
    prediction = prediction.flatten(1).float()
    target = target.flatten(1).float()
    intersection = (prediction * target).sum(dim=1)
    return intersection, prediction.sum(dim=1), target.sum(dim=1)


def dice_per_image(prediction, target):
    """Dice coefficient of each image in a batch of binary masks. Returns a tensor of shape [B]."""
    intersection, predicted, actual = _overlap(prediction, target)
    return (2 * intersection + EPS) / (predicted + actual + EPS)


def iou_per_image(prediction, target):
    """Intersection over union of each image in a batch of binary masks. Returns shape [B]."""
    intersection, predicted, actual = _overlap(prediction, target)
    return (intersection + EPS) / (predicted + actual - intersection + EPS)
