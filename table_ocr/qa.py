import argparse
import random
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .common import FIELDS, NAME, ROOT, SPLITS, normalize, read_json, read_jsonl, sha256, write_json


def verify(root):
    inventory = read_json(root / 'dataset_summary.json')
    memberships = {}
    image_hashes = {}
    crop_hashes = {}
    report = {}
    for split in SPLITS:
        receipts = read_jsonl(root / f'{split}_receipts.jsonl')
        fields = read_jsonl(root / f'{split}_fields.jsonl')
        crops = read_jsonl(root / f'{split}_crops.jsonl')
        memberships[split] = {row['receipt'] for row in receipts}
        image_hashes[split] = {row['image_sha256'] for row in receipts}
        crop_hashes[split] = {row['crop_sha256'] for row in crops}
        assert all(row['split'] == split and row['receipt'] in memberships[split] for row in [*fields, *crops])
        assert len(fields) == len({row['id'] for row in fields}) == len(FIELDS) * inventory[split]['rows']
        assert len(crops) == len({row['id'] for row in crops}) == inventory[split]['crops']
        assert sha256(root / f'{split}_crops.jsonl') == inventory[split]['crops_manifest_sha256']
        lookup = defaultdict(list)
        for row in crops:
            path = root / row['crop']
            assert sha256(path) == row['crop_sha256'], str(path)
            with Image.open(path) as image:
                assert image.format == 'PNG' and image.mode == 'RGB' and list(image.size) == row['crop_size'], str(path)
                image.load()
            assert '\t' not in row['transcript'] and '\n' not in row['transcript']
            assert row['crop'].startswith(f'crops/{split}/')
            lookup[row['field_id']].append(row)
        for field in fields:
            rows = sorted(lookup.pop(field['id'], []), key=lambda row: row['line_index'])
            if field['status'] == 'accepted':
                assert len(rows) == field['line_count'] and [row['line_index'] for row in rows] == list(range(1, len(rows) + 1))
                assert all(row['line_count'] == len(rows) and row['gold_raw'] == field['gold_raw'] for row in rows)
                assert normalize(' '.join(row['transcript'] for row in rows)) == normalize(field['gold_raw'])
                assert field['field'] == NAME or len(rows) == 1
            else:
                assert not rows
        assert not lookup
        expected_tsv = [(row['crop'], row['transcript']) for row in crops]
        tsv = (root / f'{split}.tsv').read_text(encoding='utf-8').splitlines()
        assert [tuple(line.split('\t')) for line in tsv] == expected_tsv
        report[split] = dict(receipts=len(receipts), field_records=len(fields), decoded_pngs=len(crops),
                             alignment=dict(Counter(row['alignment'] for row in crops)))
    assert not memberships['train'] & memberships['val']
    assert not image_hashes['train'] & image_hashes['val']
    report['cross_split_receipt_ids'] = 0
    report['cross_split_source_image_hashes'] = 0
    report['cross_split_identical_crop_pngs'] = len(crop_hashes['train'] & crop_hashes['val'])
    return report


def contact_sheet(rows, root, dest, font):
    columns, tile_w, tile_h = 2, 570, 100
    canvas = Image.new('RGB', (columns * tile_w, ((len(rows) + columns - 1) // columns) * tile_h), 'white')
    draw = ImageDraw.Draw(canvas)
    for index, row in enumerate(rows):
        left = index % columns * tile_w
        top = index // columns * tile_h
        draw.rectangle((left, top, left + tile_w - 1, top + tile_h - 1), outline='#d8d8d8')
        draw.text((left + 6, top + 2), f'{row["id"]} · {row["alignment"]}', fill='#315275', font=font)
        gold = '\n'.join(textwrap.wrap(row['transcript'], width=68))
        draw.multiline_text((left + 6, top + 19), gold, fill='#303030', font=font, spacing=1)
        with Image.open(root / row['crop']) as source:
            factor = min(2.5, 52 / source.height, (tile_w - 14) / source.width)
            crop = source.resize((max(1, round(source.width * factor)), max(1, round(source.height * factor))), Image.Resampling.LANCZOS)
            canvas.paste(crop, (left + 6, top + tile_h - crop.height - 3))
    canvas.save(dest)


def make_review(root, output, font_path):
    font = ImageFont.truetype(str(font_path), 13) if font_path else ImageFont.load_default(size=13)
    rng = random.Random(73)
    selected = []
    for split in SPLITS:
        rows = read_jsonl(root / f'{split}_crops.jsonl')
        buckets = defaultdict(list)
        for row in rows:
            buckets[(row['field'], row['alignment'])].append(row)
        for key in sorted(buckets):
            candidates = buckets[key]
            count = min(len(candidates), 8 if split == 'train' else 6)
            selected.extend(rng.sample(candidates, count))
    for i in range(0, len(selected), 20):
        contact_sheet(selected[i:i + 20], root, output / f'sample_{i // 20 + 1:02d}.png', font)
    write_json(output / 'sample_ids.json', [row['id'] for row in selected])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Verify all crop files and produce a reproducible visual audit sample.')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--output', type=Path, default=ROOT / 'qa')
    parser.add_argument('--font', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = verify(args.dataset)
    write_json(args.output / 'verification.json', report)
    make_review(args.dataset, args.output, args.font)
    print(report)
