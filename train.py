"""Train DMT on PartialSpoof and select the checkpoint by development segment EER."""

import argparse
import csv
import os
import platform
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import (ASVspoof2019PS, EmbeddingLoss, calculate_metrics,
                    classification_loss, evaluate, resolve_device, save_json, setup_seed)
from model import DMT


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-f', '--path-to-features', '--path_to_features', required=True)
    parser.add_argument('-o', '--out-fold', '--out_fold', required=True)
    parser.add_argument('--train-protocol', required=True)
    parser.add_argument('--dev-protocol', required=True)
    parser.add_argument('--device', default='auto', help='auto, cpu, or cuda:N')
    parser.add_argument('--seed', type=int, default=888)
    parser.add_argument('--num-epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--val-batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--lr-decay', type=float, default=0.5)
    parser.add_argument('--interval', type=int, default=5)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--lam', type=float, default=0.1)
    args = parser.parse_args()
    if min(args.num_epochs, args.batch_size, args.val_batch_size, args.interval, args.patience) < 1:
        parser.error('Epochs, batch sizes, decay interval and patience must be positive')
    if args.num_workers < 0 or not args.lr > 0 or not 0 < args.lr_decay <= 1 or not args.lam >= 0:
        parser.error('Invalid worker count, learning rate, decay factor or embedding loss weight')
    return args


def save_checkpoint(payload, destination):
    temporary = destination + '.tmp'
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def train(args):
    setup_seed(args.seed)
    device = resolve_device(args.device)
    training_set = ASVspoof2019PS(args.path_to_features, args.train_protocol, 'train')
    validation_set = ASVspoof2019PS(args.path_to_features, args.dev_protocol, 'dev')
    os.makedirs(args.out_fold, exist_ok=False)
    save_json(os.path.join(args.out_fold, 'args.json'), vars(args))
    save_json(os.path.join(args.out_fold, 'environment.json'),
              {'python': platform.python_version(), 'torch': str(torch.__version__),
               'device': str(device), 'cuda': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None})
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(training_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, generator=generator)
    val_loader = DataLoader(validation_set, batch_size=args.val_batch_size, shuffle=False,
                            num_workers=args.num_workers)
    feat_model = DMT().to(device)
    feat_optimizer = torch.optim.Adam(feat_model.parameters(), lr=args.lr,
                                      betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0005)
    emb_loss = EmbeddingLoss()
    best_eer, best_epoch, early_stop_cnt = float('inf'), 0, 0
    fields = ('epoch', 'lr', 'train_loss', 'train_seconds', 'dev_seconds',
              'dev_eer_percent', 'best_dev_eer_percent', 'best_epoch')
    log_path = os.path.join(args.out_fold, 'train_log.csv')
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(fields)
    print('Cuda device available:', device.type == 'cuda')
    print(f'DMT: train={len(training_set)}, dev={len(validation_set)}')
    print(f'Loss: padded BCE + {args.lam:g} × embedding loss')
    for epoch_num in range(args.num_epochs):
        feat_model.train()
        lr = args.lr * args.lr_decay ** (epoch_num // args.interval)
        for group in feat_optimizer.param_groups:
            group['lr'] = lr
        t0, loss_sum, count = time.perf_counter(), 0.0, 0
        print('\nEpoch: %d' % (epoch_num + 1))
        for feat, names, length, labels in tqdm(train_loader, desc='Train'):
            feat = feat.transpose(1, 2).to(device)
            labels, length = labels.to(device), length.to(device)
            feat_outputs, embedding = feat_model(feat)
            feat_loss = classification_loss(feat_outputs, labels)
            if args.lam:
                feat_loss = feat_loss + args.lam * emb_loss(embedding, length, labels)
            if not torch.isfinite(feat_loss):
                raise FloatingPointError('Nonfinite training loss')
            feat_optimizer.zero_grad(set_to_none=True)
            feat_loss.backward()
            feat_optimizer.step()
            loss_sum += feat_loss.item() * len(names)
            count += len(names)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        labels, predictions, _ = evaluate(feat_model, tqdm(val_loader, desc='Dev'), device)
        dev_metrics = calculate_metrics(labels, predictions)
        dev_seconds = time.perf_counter() - t1
        is_best = dev_metrics['eer'] < best_eer
        if is_best:
            best_eer, best_epoch, early_stop_cnt = dev_metrics['eer'], epoch_num + 1, 0
        else:
            early_stop_cnt += 1
        payload = {'variant': 'dmt', 'num_segments': 132, 'activation': 'relu',
                   'model_state_dict': feat_model.state_dict(),
                   'optimizer_state_dict': feat_optimizer.state_dict(),
                   'args': vars(args), 'epoch': epoch_num + 1,
                   'best_dev_eer': best_eer, 'best_epoch': best_epoch}
        if is_best:
            save_checkpoint(payload, os.path.join(args.out_fold, 'best.pt'))
            save_json(os.path.join(args.out_fold, 'best_dev_metrics.json'),
                      dict(dev_metrics, epoch=best_epoch, split='dev', selection='minimum segment EER'))
        save_checkpoint(payload, os.path.join(args.out_fold, 'last.pt'))
        row = (epoch_num + 1, lr, loss_sum / count, train_seconds, dev_seconds,
               dev_metrics['eer'] * 100, best_eer * 100, best_epoch)
        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow(row)
        print('Epoch: %d, dEER: %.2f%%, best_dEER: %.2f%% from epoch %d' %
              (epoch_num + 1, dev_metrics['eer'] * 100, best_eer * 100, best_epoch))
        if early_stop_cnt >= args.patience:
            print('Early stopping: %d development epochs without improvement.' % args.patience)
            break
    print('Best checkpoint:', os.path.abspath(os.path.join(args.out_fold, 'best.pt')))


if __name__ == '__main__':
    train(parse_args())
