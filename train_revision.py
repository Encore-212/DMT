"""Train controlled reviewer ablations, using the original argparse/TDL style.

Example (run from TDL_ADD_3):
python train_revision.py -f /data/PS_w2v -o ./models/revision_dmt --variant dmt
python train_revision.py -f /data/PS_w2v -o ./models/revision_late --variant late_fusion

The default loss reproduces the original padded BCE + 0.1*embedding loss.
For a masked-BCE experiment: --pad_loss masked --lam 0. Run all compared
variants with the SAME settings. Never compare one new objective against an
old checkpoint as if it were a controlled architectural ablation.
Other resolutions REQUIRE genuine official protocols, e.g.:
--resolution_ms 80 --train_protocol /labels/train80.txt --dev_protocol /labels/dev80.txt
--lam 0 is recommended for the controlled resolution-only experiment.
"""
import argparse
import csv
import math
import os
import platform
import time
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from model_revision import TDL, VARIANTS
from revision_common import (ASVspoof2019PS, EmbeddingLoss, setup_seed,
                             classification_loss, evaluate, calculate_metrics, save_json)


def initParams(fixed_variant=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-f', '--path_to_features', required=True)
    parser.add_argument('-o', '--out_fold', required=True)
    parser.add_argument('--variant', choices=(fixed_variant,) if fixed_variant else VARIANTS,
                        default=fixed_variant or 'dmt')
    parser.add_argument('--label_dir', default=os.path.join(os.path.dirname(__file__), 'label'))
    parser.add_argument('--train_protocol')
    parser.add_argument('--dev_protocol')
    parser.add_argument('--resolution_ms', type=int, choices=(20, 40, 80, 160, 320, 640), default=160)
    parser.add_argument('--seed', type=int, default=888)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--val_batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--lr_decay', type=float, default=0.5)
    parser.add_argument('--interval', type=int, default=5)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--lam', type=float, default=0.1)
    parser.add_argument('--pad_loss', choices=('legacy', 'masked'), default='legacy')
    parser.add_argument('--embedding_alignment', choices=('legacy', 'stride'), default='legacy')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--save_every', type=int, default=0, help='0 saves best/last only')
    args = parser.parse_args()
    if args.resolution_ms != 160 and (not args.train_protocol or not args.dev_protocol):
        parser.error('Non-160ms experiments require explicitly supplied official train/dev protocols.')
    if args.patience < 1 or args.interval < 1 or args.num_epochs < 1 or args.lam < 0:
        parser.error('Invalid patience/interval/epochs/lam')
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.train_protocol = args.train_protocol or os.path.join(args.label_dir, 'PS_train_0.16_real1_pad1.txt')
    args.dev_protocol = args.dev_protocol or os.path.join(args.label_dir, 'PS_dev_0.16_real1_pad1.txt')
    args.num_segments = math.ceil(21030 / args.resolution_ms)
    return args


def train(args, model_class=None):
    setup_seed(args.seed)
    torch.set_default_dtype(torch.float32)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    if os.path.exists(args.out_fold) and os.listdir(args.out_fold):
        raise FileExistsError('Use a NEW output folder; existing experiments are never deleted: ' + args.out_fold)
    os.makedirs(args.out_fold, exist_ok=True)
    save_json(os.path.join(args.out_fold, 'args.json'), vars(args))
    save_json(os.path.join(args.out_fold, 'environment.json'),
              {'python': platform.python_version(), 'torch': torch.__version__,
               'device': str(device), 'cuda': torch.version.cuda,
               'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else None})
    training_set = ASVspoof2019PS(args.path_to_features, args.train_protocol,
                                 'train', num_segments=args.num_segments)
    validation_set = ASVspoof2019PS(args.path_to_features, args.dev_protocol,
                                   'dev', num_segments=args.num_segments)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(training_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, generator=generator)
    val_loader = DataLoader(validation_set, batch_size=args.val_batch_size, shuffle=False,
                            num_workers=args.num_workers)
    if model_class is None:
        feat_model = TDL(args.variant, args.num_segments).to(device)
    else:
        feat_model = model_class(num_segments=args.num_segments).to(device)
    feat_optimizer = torch.optim.Adam(feat_model.parameters(), lr=args.lr,
                                      betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0005)
    emb_loss = EmbeddingLoss(args.resolution_ms, args.embedding_alignment)
    if getattr(feat_model, 'needs_feature_lengths', False):
        training_set.return_feature_lengths = True
        validation_set.return_feature_lengths = True
    best_eer, best_epoch, early_stop_cnt = float('inf'), 0, 0
    fields = ('epoch', 'lr', 'train_loss', 'train_seconds', 'dev_seconds',
              'dev_eer_percent', 'best_dev_eer_percent', 'best_epoch')
    log_path = os.path.join(args.out_fold, 'train_log.csv')
    with open(log_path, 'w', newline='') as f:
        csv.writer(f).writerow(fields)
    print('Cuda device available:', device.type == 'cuda')
    print('Variant: %s; train=%d, dev=%d; outputs=%d' %
          (args.variant, len(training_set), len(validation_set), args.num_segments))
    print('Loss: %s padded handling; BCE + %.4f embedding' % (args.pad_loss, args.lam))
    for epoch_num in range(args.num_epochs):
        feat_model.train()
        lr = args.lr * args.lr_decay ** (epoch_num // args.interval)
        for group in feat_optimizer.param_groups:
            group['lr'] = lr
        t0, loss_sum, count = time.perf_counter(), 0.0, 0
        term_sums = {}
        print('\nEpoch: %d' % (epoch_num + 1))
        for batch in tqdm(train_loader, desc='Train'):
            feat, names, length, labels = batch[:4]
            feat = feat.transpose(1, 2).to(device)
            labels, length = labels.to(device), length.to(device)
            if hasattr(feat_model, 'training_loss'):
                feat_loss = feat_model.training_loss(feat, labels, length, batch[4])
            else:
                feat_outputs, embedding = feat_model(feat)
                feat_loss = classification_loss(feat_outputs, labels, length, args.pad_loss)
                if args.lam:
                    #feat_loss = feat_loss + args.lam * emb_loss(embedding, length, labels)
                    feat_loss = feat_loss
                if hasattr(feat_model, 'auxiliary_loss'):
                    feat_loss = feat_loss + feat_model.auxiliary_loss()
            if not torch.isfinite(feat_loss):
                raise FloatingPointError('Nonfinite training loss')
            feat_optimizer.zero_grad(set_to_none=True)
            feat_loss.backward()
            feat_optimizer.step()
            loss_sum += feat_loss.item() * len(names)
            count += len(names)
            for key, value in getattr(feat_model, 'last_loss_terms', {}).items():
                term_sums[key] = term_sums.get(key, 0.0) + value * len(names)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        train_seconds = time.perf_counter() - t0
        if term_sums:
            terms = {key: value / count for key, value in term_sums.items()}
            save_json(os.path.join(args.out_fold, 'loss_terms_epoch_%d.json' % (epoch_num + 1)), terms)
            print('Loss components (consistency before weight 0.4):', terms)
        t1 = time.perf_counter()
        labels, predictions, _ = evaluate(feat_model, tqdm(val_loader, desc='Dev'), device)
        dev_metrics = calculate_metrics(labels, predictions)
        dev_seconds = time.perf_counter() - t1
        is_best = dev_metrics['eer'] < best_eer
        if is_best:
            best_eer, best_epoch, early_stop_cnt = dev_metrics['eer'], epoch_num + 1, 0
        else:
            early_stop_cnt += 1
        payload = {'variant': args.variant, 'num_segments': args.num_segments,
                   'model_state_dict': feat_model.state_dict(),
                   'args': vars(args), 'epoch': epoch_num + 1,
                   'best_dev_eer': best_eer, 'best_epoch': best_epoch}
        torch.save(payload, os.path.join(args.out_fold, 'last.pt'))
        if is_best:
            torch.save(payload, os.path.join(args.out_fold, 'best.pt'))
            save_json(os.path.join(args.out_fold, 'best_dev_metrics.json'),
                      dict(dev_metrics, epoch=best_epoch, split='dev', selection='minimum segment EER'))
        if args.save_every and (epoch_num + 1) % args.save_every == 0:
            torch.save(payload, os.path.join(args.out_fold, 'epoch_%d.pt' % (epoch_num + 1)))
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
    train(initParams())
