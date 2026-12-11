import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .common import (NAME, OFFICIAL_URL, OFFICIAL_WEIGHTS, POS_MODEL, ROOT, SPLITS, name_key,
                     read_json, read_jsonl, sha256, write_json, write_jsonl)
from .metrics import field_predictions, summarize
from .recognizer import TableRecognizer


def load_data(root):
    summary = read_json(root / 'dataset_summary.json')
    datasets = {}
    seen_receipts = set()
    seen_images = set()
    for split in SPLITS:
        crops_path = root / f'{split}_crops.jsonl'
        if sha256(crops_path) != summary[split]['crops_manifest_sha256']:
            raise ValueError(f'{split} crop manifest hash mismatch')
        crops = read_jsonl(crops_path)
        fields = read_jsonl(root / f'{split}_fields.jsonl')
        receipts = read_jsonl(root / f'{split}_receipts.jsonl')
        membership = {r['receipt'] for r in receipts}
        image_hashes = {r['image_sha256'] for r in receipts}
        if membership & seen_receipts or image_hashes & seen_images:
            raise ValueError('Train and Validation overlap')
        seen_receipts.update(membership)
        seen_images.update(image_hashes)
        for row in [*fields, *crops]:
            if row['split'] != split or row['receipt'] not in membership:
                raise ValueError(f'{split} manifest contains a record outside its split')
        ids = [crop['id'] for crop in crops]
        if len(set(ids)) != len(ids) or not ids:
            raise ValueError(f'{split}: no crops or duplicate crop IDs')
        for crop in crops:
            path = Path(crop['crop'])
            if (path.is_absolute() or '..' in path.parts or path.parts[:2] != ('crops', split)
                    or sha256(root / path) != crop['crop_sha256']):
                raise ValueError(f'{split}: invalid crop path or hash for {crop["id"]}')
        datasets[split] = dict(crops=crops, fields=fields)
    return datasets


@torch.no_grad()
def encode_crops(reader, root, crops, batch_size):
    """Cache the fixed CNN outputs, grouping equal image widths before inference."""
    groups = defaultdict(list)
    for crop in crops:
        groups[reader.width(crop['crop_size'])].append(crop)
    result = []
    reader.model.cnn.eval()
    for width in sorted(groups):
        entries = groups[width]
        features = None
        for offset in range(0, len(entries), batch_size):
            images = []
            for row in entries[offset:offset + batch_size]:
                with Image.open(root / row['crop']) as image:
                    if list(image.size) != row['crop_size']:
                        raise ValueError(f'Crop size changed: {row["id"]}')
                    images.append(image.convert('RGB'))
            chunk = reader.model.cnn(reader.tensor(images)).transpose(0, 1).contiguous().cpu()
            if features is None:
                features = torch.empty((len(entries), *chunk.shape[1:]), dtype=chunk.dtype)
            features[offset:offset + len(chunk)] = chunk
        result.append((entries, features))
    return result


def evaluate(reader, cached, data, batch_size):
    reader.model.eval()
    predictions = []
    for rows, features in cached:
        for offset in range(0, len(rows), batch_size):
            batch = features[offset:offset + batch_size].transpose(0, 1).contiguous().to(reader.device)
            output = reader.read_features(batch)
            predictions.extend(dict(row, **pred) for row, pred in zip(rows[offset:offset + batch_size], output))
    predictions.sort(key=lambda row: row['id'])
    train_fields = [row for row in data['train']['fields'] if row['field'] == NAME]
    names = {name_key(row['gold_raw']) for row in train_fields}
    training_names = {name_key(row['gold_raw']) for row in train_fields if row['status'] == 'accepted'}
    fields = field_predictions(predictions, data['val']['fields'], names, training_names)
    return summarize(predictions, fields), predictions, fields


def save_eval(output, label, evaluation):
    metrics, crops, fields = evaluation
    write_json(output / f'{label}_metrics.json', metrics)
    write_jsonl(output / f'{label}_crop_predictions.jsonl', crops)
    write_jsonl(output / f'{label}_field_predictions.jsonl', fields)


def write_comparison(output, before, after):
    keys = ('cer', 'wer', 'exact_match', 'numeric_accuracy')
    comparisons = {**before['field_metrics'],
                   'unseen_product_names': before['unseen_product_names'],
                   'multiline_product_names': before['multiline_product_names']}
    result = {}
    for label, left in comparisons.items():
        right = after['field_metrics'].get(label, after.get(label))
        if left['samples'] != right['samples']:
            raise ValueError(f'Evaluation denominators changed for {label}')
        result[label] = {'samples': left['samples'], 'numeric_samples': left['numeric_eligible']}
        for key in keys:
            delta = right[key] - left[key] if left[key] is not None and right[key] is not None else None
            result[label][key] = dict(baseline=left[key], fine_tuned=right[key], delta=delta)
    write_json(output / 'comparison.json', result)


def batch_specs(cached, batch_size, rng):
    specs = []
    for index, (rows, _) in enumerate(cached):
        indices = list(range(len(rows)))
        rng.shuffle(indices)
        specs.extend((index, indices[i:i + batch_size]) for i in range(0, len(indices), batch_size))
    rng.shuffle(specs)
    return specs


def train_epoch(reader, cached, optimizer, encodings, batch_size, rng, epoch, log):
    reader.model.transformer.train()
    batch_plan = batch_specs(cached, batch_size, rng)
    running_sum = running_count = 0
    for step, (index, ids) in enumerate(batch_plan, 1):
        rows, features = cached[index]
        batch = features[ids].transpose(0, 1).contiguous().to(reader.device)
        tokens = torch.nn.utils.rnn.pad_sequence([encodings[rows[i]['id']] for i in ids],
                                                 batch_first=True, padding_value=reader.vocab.pad).to(reader.device)
        optimizer.zero_grad(set_to_none=True)
        logits = reader.model.transformer(batch, tokens[:, :-1].T.contiguous())
        correct = tokens[:, 1:]
        # Give each crop equal weight regardless of transcript length.
        losses = F.cross_entropy(logits.transpose(1, 2), correct,
                                 ignore_index=reader.vocab.pad, reduction='none')
        loss = (losses.sum(1) / (correct != reader.vocab.pad).sum(1)).mean()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(reader.model.transformer.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        running_sum += loss.item() * len(ids)
        running_count += len(ids)
        if step % 30 == 0 or step == len(batch_plan):
            log('step', epoch=epoch, step=step, steps=len(batch_plan), loss=running_sum / running_count,
                grad_norm=grad_norm.item())
    return running_sum / running_count


def checkpoint(model, path):
    pending = path.with_suffix('.part')
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, pending)
    pending.replace(path)


def run(args):
    if args.torch_threads < 1 or args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        raise ValueError('Thread count, batch size, epochs and patience must be positive')
    if args.lr <= 0:
        raise ValueError('Learning rate must be positive')
    torch.set_num_threads(args.torch_threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable')
    # Fixed seed, deterministic cuDNN convolution selection. Floating-point results can vary by device.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data = load_data(args.dataset)
    checkpoint_hash = sha256(args.weights)
    if args.origin == 'official' and checkpoint_hash != '0921503a41375a0584268e23ef3d414ea478a8fe8777865c7745d38f2d0bc5db':
        raise ValueError('Expected the official VietOCR v0.3.2 VGG-Seq2Seq release artifact')
    if args.origin == 'pos' and checkpoint_hash != read_json(POS_MODEL / 'checkpoint.json')['checkpoint_sha256']:
        raise ValueError('POS checkpoint hash mismatch')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()

    def log(event, **values):
        row = dict(event=event, elapsed_seconds=round(time.perf_counter() - started, 3), **values)
        with (args.output / 'training_log.jsonl').open('a', encoding='utf-8', newline='\n') as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(row, flush=True)

    run_config = dict(run_mode='eval_only' if args.eval_only else 'train', checkpoint_origin=args.origin,
                      checkpoint_file=str(args.weights), checkpoint_sha256=checkpoint_hash,
                      upstream_url=OFFICIAL_URL if args.origin == 'official' else None,
                      dataset=str(args.dataset), dataset_summary_sha256=sha256(args.dataset / 'dataset_summary.json'),
                      seed=args.seed, device=device, gpu=torch.cuda.get_device_name(device) if device.startswith('cuda') else None,
                      torch=str(torch.__version__), numpy=np.__version__, batch_size=args.batch_size,
                      max_epochs=args.epochs, patience=args.patience, learning_rate=args.lr,
                      freeze_cnn=True, selection='validation product-name CER, then overall field CER')
    write_json(args.output / 'run_config.json', run_config)
    log('start', **run_config)
    reader = TableRecognizer(args.weights, device)
    reader.model.cnn.requires_grad_(False)
    valid = encode_crops(reader, args.dataset, data['val']['crops'], args.batch_size)
    baseline = evaluate(reader, valid, data, args.batch_size)
    save_eval(args.output, 'baseline', baseline)
    log('baseline', overall=baseline[0]['field_metrics']['overall'], name=baseline[0]['field_metrics'][NAME],
        unseen=baseline[0]['unseen_product_names'])
    if args.eval_only:
        log('done')
        return

    train = encode_crops(reader, args.dataset, data['train']['crops'], args.batch_size)
    encodings = {row['id']: torch.tensor(reader.vocab.encode(row['transcript']), dtype=torch.long)
                 for row in data['train']['crops']}
    log('train_cache_ready', samples=len(encodings))
    optimizer = torch.optim.AdamW(reader.model.transformer.parameters(), lr=args.lr, weight_decay=0.01)
    best, best_epoch = (float('inf'), float('inf')), 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(reader, train, optimizer, encodings, args.batch_size, rng, epoch, log)
        evaluation = evaluate(reader, valid, data, args.batch_size)
        fields = evaluation[0]['field_metrics']
        objective = (fields[NAME]['cer'], fields['overall']['cer'])
        improved = objective < best
        if improved:
            best, best_epoch = objective, epoch
            checkpoint(reader.model, args.output / 'best.pth')
            save_eval(args.output, 'fine_tuned', evaluation)
            write_comparison(args.output, baseline[0], evaluation[0])
            write_json(args.output / 'best_checkpoint.json',
                       dict(epoch=epoch, checkpoint_sha256=sha256(args.output / 'best.pth'),
                            initial_checkpoint_sha256=checkpoint_hash, validation_name_cer=best[0],
                            validation_overall_cer=best[1], architecture='vgg19_bn+seq2seq',
                            config_sha256={file: sha256(POS_MODEL / file) for file in ('base.yml', 'vgg-seq2seq.yml')},
                            input=dict(height=32, min_width=32, max_width=512, color='RGB'), decoder='greedy'))
        log('epoch', epoch=epoch, improved=improved, train_loss=loss, name=fields[NAME],
            overall=fields['overall'], unseen=evaluation[0]['unseen_product_names'])
        if epoch - best_epoch >= args.patience:
            break
    log('done', best_epoch=best_epoch)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Benchmark and fine-tune supplied VietOCR on receipt line crops.')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weights', type=Path, default=OFFICIAL_WEIGHTS)
    parser.add_argument('--origin', choices=('official', 'pos', 'custom'), default='official')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--lr', type=float, default=0.0002)
    parser.add_argument('--seed', type=int, default=73)
    parser.add_argument('--torch-threads', type=int, default=4)
    parser.add_argument('--eval-only', action='store_true')
    run(parser.parse_args())
