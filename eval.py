import numpy as np
import torch
from sklearn.metrics import precision_recall_curve


def cls(probs, labels, cutoff=0.5):
    probs = probs.detach().cpu().reshape(-1)
    labels = labels.detach().cpu().reshape(-1)

    predHigh = probs >= cutoff
    predLow = ~predHigh
    actualHigh = labels == 1
    actualLow = labels == 0

    tp = (actualHigh & predHigh).sum().item()
    fp = (actualLow & predHigh).sum().item()
    fn = (actualHigh & predLow).sum().item()
    prec = 0.0
    rec = float("nan")
    f1 = 0.0

    if tp + fp:
        prec = tp / (tp + fp)
    if tp + fn:
        rec = tp / (tp + fn)
    if 2 * tp + fp + fn:
        f1 = 2 * tp / (2 * tp + fp + fn)

    totalPos = labels.sum().item()
    ap = float("nan")

    if totalPos:
        order = torch.argsort(probs, descending=True)
        probs = probs[order]
        labels = labels[order]
        ap = 0.0
        seenPos = 0.0
        prevPos = 0.0

        for i in range(len(probs)):
            seenPos += labels[i].item()
            if i == len(probs) - 1 or probs[i] != probs[i + 1]:
                ap += (seenPos - prevPos) / totalPos * seenPos / (i + 1)
                prevPos = seenPos

    return {"ap": ap, "precision": prec, "recall": rec,
            "f1": f1}


def chooseCutoff(probs, labels):
    precision, recall, cutoffs = precision_recall_curve(
        labels.numpy().reshape(-1), probs.numpy().reshape(-1)
    )
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(cutoffs[f1.argmax()])


def reg(preds, actual, mean, std):
    preds = preds.detach().cpu().reshape(-1)
    actual = actual.detach().cpu().reshape(-1)
    preds = torch.expm1(preds * std + mean)
    diff = preds - actual

    return {"mae": diff.abs().mean().item(),
            "rmse": (diff ** 2).mean().sqrt().item()}
