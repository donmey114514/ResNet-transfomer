from typing import Iterable, List


def exact_match_accuracy(pred_texts: List[str], gt_texts: List[str]) -> float:
    assert len(pred_texts) == len(gt_texts)
    correct = sum(int(p.strip() == g.strip()) for p, g in zip(pred_texts, gt_texts))
    return correct / max(1, len(gt_texts))


def token_accuracy(pred_texts: Iterable[str], gt_texts: Iterable[str]) -> float:
    total, correct = 0, 0
    for pred, gt in zip(pred_texts, gt_texts):
        p_tokens = pred.split()
        g_tokens = gt.split()
        for i, g in enumerate(g_tokens):
            total += 1
            if i < len(p_tokens) and p_tokens[i] == g:
                correct += 1
    return correct / max(1, total)
