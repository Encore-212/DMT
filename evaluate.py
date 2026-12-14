"""Evaluate DMT on the valid 160 ms PartialSpoof segments."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import (ASVspoof2019PS, calculate_metrics, evaluate, resolve_device,
                    save_json, save_utterances)
from model import DMT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('-f', '--path-to-features', '--path_to_features', required=True)
    parser.add_argument('-o', '--out-fold', '--out_fold', type=Path, required=True)
    parser.add_argument('--protocol', required=True)
    parser.add_argument('--part', choices=('dev', 'eval'), default='eval')
    parser.add_argument('--device', default='auto', help='auto, cpu, or cuda:N')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error('Use a threshold in [0, 1], a positive batch size, and a nonnegative worker count')
    return args


def load_model(checkpoint, device):
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError('Expected a DMT state dictionary or training checkpoint')
    if 'model_state_dict' in payload:
        if payload.get('variant', 'dmt') != 'dmt' or payload.get('num_segments', 132) != 132:
            raise ValueError('Expected a full DMT 160 ms checkpoint')
        activation = payload.get('activation')
        if activation is not None and activation != 'relu':
            raise ValueError(f'Expected a ReLU checkpoint, got activation={activation}')
        state = payload['model_state_dict']
    else:
        state = payload
    # Original inc_trans_CNN.py stored an unused convolution and batch norm.
    unused = ('res.conv2.', 'res.bn2.')
    state = {name: value for name, value in state.items() if not name.startswith(unused)}
    model = DMT()
    model.load_state_dict(state, strict=True)
    return model.to(device)


def test(args):
    device = resolve_device(args.device)
    dataset = ASVspoof2019PS(args.path_to_features, args.protocol, args.part)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers)
    model = load_model(args.checkpoint, device)
    args.out_fold.mkdir(parents=True, exist_ok=False)
    labels, scores, utterances = evaluate(model, tqdm(loader, desc=args.part), device)
    segment_metrics = calculate_metrics(labels, scores, args.threshold)

    result = {'split': args.part, 'resolution_ms': 160, 'activation': 'relu',
              'num_utterances': len(utterances), 'segment': segment_metrics}
    utterance_labels = np.array([item['label'] for item in utterances])
    utterance_scores = np.array([item['min'] for item in utterances])
    result['utterance_aggregation'] = 'min'
    if np.unique(utterance_labels).size == 2:
        result['utterance'] = calculate_metrics(utterance_labels, utterance_scores, args.threshold)
    else:
        result['utterance'] = None

    np.save(args.out_fold / 'final_label.npy', labels)
    np.save(args.out_fold / 'final_pred.npy', scores)
    save_utterances(args.out_fold / 'utterance_scores.csv', utterances)
    save_json(args.out_fold / 'metrics.json', result)
    with (args.out_fold / 'metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(('level', 'positive_class', 'eer_percent', 'precision_percent',
                         'recall_percent', 'f1_percent'))
        for level in ('segment', 'utterance'):
            metrics = result[level]
            if metrics is None:
                continue
            for positive in ('bonafide', 'spoof'):
                m = metrics[positive]
                writer.writerow((level, positive, 100 * metrics['eer'], 100 * m['precision'],
                                 100 * m['recall'], 100 * m['f1']))
    print(f"Segment EER: {segment_metrics['eer']:.2%}")
    for positive in ('bonafide', 'spoof'):
        values = segment_metrics[positive]
        print(f"{positive}: precision {values['precision']:.2%}, "
              f"recall {values['recall']:.2%}, F1 {values['f1']:.2%}")
    print(f"Results: {args.out_fold.resolve()}")


if __name__ == '__main__':
    test(parse_args())
