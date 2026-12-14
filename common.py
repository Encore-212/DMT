"""PartialSpoof features, training objectives, and evaluation metrics."""
import ast
import csv
import json
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from sklearn.metrics import roc_curve, precision_recall_fscore_support, confusion_matrix


def resolve_device(requested):
    if requested == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    device = torch.device(requested)
    if device.type == 'cuda':
        if not torch.cuda.is_available() or (device.index is not None and device.index >= torch.cuda.device_count()):
            raise ValueError(f'Requested device {requested} is unavailable')
    elif device.type != 'cpu':
        raise ValueError('Device must be auto, cpu, or cuda:N')
    return device


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def save_json(path, value):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


class ASVspoof2019PS(Dataset):
    def __init__(self, path_to_features, protocol, part='train', feat_len=1050,
                 num_segments=132, feature='xls-r-300m'):
        self.path = os.path.join(path_to_features, part, feature)
        self.feat_len = feat_len
        self.num_segments = num_segments
        self.all_info = []
        with open(protocol, encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                filename, length, label = line.strip().split(maxsplit=2)
                if filename in ('.', '..') or '/' in filename or chr(92) in filename:
                    raise ValueError('Expected an utterance ID without directories: ' + filename)
                length = int(length)
                values = np.asarray(ast.literal_eval(label), dtype=np.float32)
                if values.ndim != 1 or not 0 < length <= num_segments or len(values) < length:
                    raise ValueError('Invalid segment label/length: ' + filename)
                if not np.isin(values, [0, 1]).all():
                    raise ValueError('Labels must be binary: ' + filename)
                # Normalize padded and unpadded protocols to the same label tensor.
                if len(values) != num_segments and len(values) != length:
                    raise ValueError('Protocol resolution does not match --resolution_ms: ' + filename)
                padded = np.zeros(num_segments, dtype=np.float32)
                padded[:length] = values[:length]
                self.all_info.append((filename, length, padded))
        if not self.all_info:
            raise ValueError('Empty protocol: ' + protocol)

    def __len__(self):
        return len(self.all_info)

    def __getitem__(self, idx):
        filename, length, label = self.all_info[idx]
        path = os.path.join(self.path, filename + '.pt')
        feat = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(feat, torch.Tensor):
            raise ValueError('Expected a feature tensor: ' + path)
        if feat.ndim == 3 and feat.shape[0] == 1:
            feat = feat.squeeze(0)
        if feat.ndim != 2 or feat.shape[0] == 0 or feat.shape[1] != 1024:
            raise ValueError('Expected [T,1024] or [1,T,1024]: ' + path)
        if feat.shape[0] > self.feat_len:
            raise ValueError('Feature exceeds 1050 frames; align crop and labels explicitly: ' + path)
        feat = F.pad(feat.float(), (0, 0, 0, self.feat_len - feat.shape[0]))
        return feat, filename, length, torch.from_numpy(label.copy())


def classification_loss(scores, labels):
    # The 160 ms training protocol includes zero-padded label positions in BCE.
    return F.binary_cross_entropy(scores, labels)


class EmbeddingLoss(torch.nn.Module):
    """Hard-pair cosine loss with the original proportional frame alignment."""

    def forward(self, embeddings, lengths, labels):
        total = embeddings.sum() * 0.0
        t, n = embeddings.shape[-1], labels.shape[-1]
        width = max(1, t // n)
        for emb, length, label in zip(embeddings, lengths, labels):
            length = int(length.item())
            starts = torch.arange(length, device=emb.device)
            starts = starts * t // n
            idx = starts[:, None] + torch.arange(width, device=emb.device)[None]
            valid = idx < t
            groups = label[:length, None].expand_as(idx)
            real_idx = idx[valid & (groups == 1)]
            fake_idx = idx[valid & (groups == 0)]
            if real_idx.numel() == 0 or fake_idx.numel() == 0:
                continue
            real = F.normalize(emb[:, real_idx].t(), dim=1)
            fake = F.normalize(emb[:, fake_idx].t(), dim=1)
            rr, ff, rf = real @ real.t(), fake @ fake.t(), real @ fake.t()
            total = total + F.relu(0.9 - rr.min(1).values).mean()
            total = total + F.relu(0.9 - ff.min(1).values).mean()
            total = total + F.relu(rf.max(0).values - 0.1).mean()
            total = total + F.relu(rf.max(1).values - 0.1).mean()
        return total / embeddings.shape[0]


def calculate_metrics(labels, scores, threshold=0.5):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError('Invalid labels/scores')
    if np.unique(labels).size != 2:
        raise ValueError('EER requires both real and spoof examples')
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1, drop_intermediate=True)
    fnr = 1.0 - tpr
    idx = np.argmin(np.abs(fnr - fpr))
    p, r, f, _ = precision_recall_fscore_support(
        labels, scores >= threshold, average=None, labels=[0, 1], zero_division=0)
    return {'eer': float(fpr[idx]), 'eer_balanced': float((fpr[idx] + fnr[idx]) / 2),
            'eer_threshold': float(thresholds[idx]) if np.isfinite(thresholds[idx]) else None,
            'decision_threshold': float(threshold), 'num_examples': int(len(labels)),
            'spoof': {'precision': float(p[0]), 'recall': float(r[0]), 'f1': float(f[0])},
            'bonafide': {'precision': float(p[1]), 'recall': float(r[1]), 'f1': float(f[1])},
            'confusion_matrix_true_rows_pred_columns_0spoof_1real':
                confusion_matrix(labels, scores >= threshold, labels=[0, 1]).tolist(),
            'eer_definition': 'nearest ROC FPR, used for checkpoint selection; score high = real'}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_scores, utterances = [], [], []
    for feat, names, lengths, labels in loader:
        scores, _ = model(feat.transpose(1, 2).to(device))
        scores = scores.detach().cpu()
        if scores.shape != labels.shape:
            raise ValueError('Output/label shape mismatch: %s vs %s' % (scores.shape, labels.shape))
        for i, name in enumerate(names):
            length = int(lengths[i])
            score = scores[i, :length].numpy()
            label = labels[i, :length].numpy()
            all_scores.append(score)
            all_labels.append(label)
            utterances.append({'filename': name, 'length': length,
                               'label': int(np.all(label == 1)),
                               'min': float(score.min()), 'mean': float(score.mean()),
                               'geomean': float(np.exp(np.log(np.clip(score, 1e-8, 1)).mean()))})
    if not all_labels:
        raise ValueError('Empty evaluation loader')
    return np.concatenate(all_labels), np.concatenate(all_scores), utterances


def save_utterances(path, utterances):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=('filename', 'length', 'label', 'min', 'mean', 'geomean'))
        writer.writeheader()
        writer.writerows(utterances)
