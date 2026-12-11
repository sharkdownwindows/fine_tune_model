import argparse
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .common import (FIELDS, HANDOFF, NAME, POS_MODEL, ROOT, SPLITS, nfc, normalize,
                     path_load, read_json, receipt_id, sha256, write_json, write_jsonl)
from .geometry import bounds, crop_polygon, overlap, points_from_evidence, size, trim_index_prefix, union_polygon
from .metrics import edit_distance


@dataclass
class Block:
    id: str
    text: str
    confidence: float
    points: np.ndarray
    box: tuple
    trimmed_prefix: str = ''


@dataclass
class Line:
    blocks: tuple
    text: str
    box: tuple

    @property
    def ids(self):
        return tuple(block.id for block in self.blocks)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def adjacent(left, right):
    _, h1 = size(left.box)
    _, h2 = size(right.box)
    gap = right.box[0] - left.box[2]
    _, v_overlap = overlap(left.box, right.box)
    return (-0.20 * min(h1, h2) <= gap <= 0.65 * max(h1, h2)
            and v_overlap >= 0.62 * min(h1, h2) and min(h1, h2) >= 0.55 * max(h1, h2))


def candidate_lines(blocks, max_chars):
    blocks = sorted(blocks, key=lambda block: block.box[0])
    by_text = defaultdict(list)

    def extend(indices, text):
        selected = tuple(blocks[i] for i in indices)
        if len(text) > max_chars:
            return
        polygon = np.concatenate([block.points for block in selected])
        by_text[text].append(Line(selected, text, bounds(polygon)))
        last = indices[-1]
        for i in range(last + 1, len(blocks)):
            if adjacent(blocks[last], blocks[i]) and adjacent_enough(selected[0], blocks[i]):
                extend((*indices, i), text + ' ' + normalize(blocks[i].text))

    for index, block in enumerate(blocks):
        if normalize(block.text):
            extend((index,), normalize(block.text))
    return by_text


def adjacent_enough(first, other):
    _, h1 = size(first.box)
    _, h2 = size(other.box)
    return overlap(first.box, other.box)[1] >= 0.53 * min(h1, h2)


def continuation(previous, current):
    wa, ha = size(previous.box)
    wb, hb = size(current.box)
    dy = (current.box[1] + current.box[3] - previous.box[1] - previous.box[3]) / 2
    dx = abs(previous.box[0] - current.box[0])
    return (0.64 * max(ha, hb) <= dy <= 2.4 * max(ha, hb)
            and min(ha, hb) >= 0.50 * max(ha, hb)
            and (overlap(previous.box, current.box)[0] >= 0.40 * min(wa, wb)
                 or dx <= max(ha, hb)))


def name_matches(gold, candidates, anchor, compact=False):
    if compact:
        compressed = defaultdict(list)
        for text, lines in candidates.items():
            compressed[text.replace(' ', '')].extend(lines)
        candidates = compressed
    tokens = list(re.finditer(r'\S+', gold))
    solutions = []

    def match(start, lines):
        if len(solutions) >= 2:
            return
        if start == len(tokens):
            if not anchor or any(anchor in line.ids for line, _ in lines):
                solutions.append(lines)
            return
        for end in range(start + 1, len(tokens) + 1):
            text = gold[tokens[start].start():tokens[end - 1].end()]
            key = normalize(text)
            for line in candidates.get(key.replace(' ', '') if compact else key, []):
                if not lines or continuation(lines[-1][0], line):
                    match(end, [*lines, (line, text)])

    match(0, [])
    return solutions


def contains_other_ink(line, polygon, blocks):
    for block in blocks:
        if block.id in line.ids or not all(overlap(line.box, block.box)):
            continue
        area, _ = cv2.intersectConvexConvex(polygon, block.points)
        if area > 0.18 * cv2.contourArea(block.points):
            return True
    return False


def proposal_text(text):
    folded = unicodedata.normalize('NFD', text.casefold().replace('đ', 'd'))
    return ''.join(char for char in folded if not char.isspace() and not unicodedata.combining(char))


def suffix_variants(index, anchor, image):
    if not anchor or not re.fullmatch(r'[0-9]{1,2}', index) or not normalize(anchor.text).startswith(index):
        return []
    remainder = normalize(anchor.text)[len(index):].lstrip()
    delimiter = remainder[:1] if remainder[:1] in {'.', '/', ')', ':', ','} else ''
    suffix = remainder[len(delimiter):].lstrip()
    if not suffix or suffix[0].isdigit():
        return []
    trimmed = trim_index_prefix(image, anchor.points, index + delimiter)
    if trimmed is None:
        return []
    return [replace(anchor, text=suffix, points=trimmed, box=bounds(trimmed), trimmed_prefix=index + delimiter)]


def blocks_in_row(row, all_blocks):
    inside = []
    for block_id in row['ocr_block_ids']:
        block = all_blocks[block_id]
        w, h = size(block.box)
        x, y = overlap(block.box, row['bbox'])
        if x * y >= 0.65 * w * h:
            inside.append(block)
    return inside


def propose_name(gold, row, blocks, all_blocks, image):
    """Propose a crop for visual review when the legacy OCR disagrees with gold."""
    gold = nfc(gold).strip()
    key = proposal_text(gold)
    anchor_id = row['anchor_block_id']
    anchor = next((block for block in blocks if block.id == anchor_id), None)
    if not anchor or len(key) < 5 or row['ambiguous_anchor']:
        return None
    variants = suffix_variants(row['master_data']['stt'].strip(), anchor, image)
    pools = [blocks, *[[variant if block.id == anchor_id else block for block in blocks] for variant in variants]]
    choices = []
    for subset in pools:
        for text, lines in candidate_lines(subset, len(gold) + 8).items():
            proposal = proposal_text(text)
            if not proposal or abs(len(proposal) - len(key)) > max(2, round(0.11 * len(key))):
                continue
            distance = edit_distance(key, proposal)
            if distance > max(1, round(0.11 * len(key))):
                continue
            for line in lines:
                if anchor_id in line.ids:
                    polygon = union_polygon([block.points for block in line.blocks])
                    if not contains_other_ink(line, polygon, all_blocks.values()):
                        choices.append((distance, not any(b.trimmed_prefix for b in line.blocks), line, polygon))
    if not choices:
        return None
    _, _, line, polygon = min(choices, key=lambda choice: (choice[0], choice[1], len(choice[2].blocks)))
    return line, polygon


def propose_unit(gold, row, blocks, all_blocks, image):
    if row['ambiguous_anchor']:
        return None
    key = proposal_text(gold)
    candidates = [block for block in blocks if block.id != row['anchor_block_id']
                  and proposal_text(block.text) == key]
    if len(candidates) != 1:
        return None
    block = candidates[0]
    line = Line((block,), normalize(block.text), block.box)
    if not contains_other_ink(line, block.points, all_blocks.values()):
        return line, block.points
    return None


REVIEW_PROPOSERS = {NAME: propose_name, 'don_vi_tinh': propose_unit}


def select_fields(gold, blocks, row, vocab, image):
    eligible = {}
    skipped = {}
    for field, raw in gold.items():
        text = nfc(raw).strip()
        if not text:
            skipped[field] = 'empty_gold'
        elif set(text) - vocab or '\t' in text or '\n' in text or '\r' in text:
            skipped[field] = 'unsupported_transcript'
        else:
            eligible[field] = text
    max_chars = max((len(value) for value in eligible.values()), default=0) + 10
    candidates = candidate_lines(blocks, max_chars)
    options = {}
    for field, text in eligible.items():
        if field == NAME:
            anchor_id = row['anchor_block_id']
            matches = name_matches(text, candidates, anchor_id)
            if not matches:
                matches = name_matches(text, candidates, anchor_id, compact=True)
            index = eligible.get('stt', '')
            if not matches and re.fullmatch(r'[0-9]{1,2}', index):
                anchor = next((block for block in blocks if block.id == anchor_id), None)
                for variant in suffix_variants(index, anchor, image):
                    if normalize(text).replace(' ', '').startswith(variant.text.replace(' ', '')):
                        trimmed_blocks = [variant if block.id == anchor_id else block for block in blocks]
                        repaired_candidates = candidate_lines(trimmed_blocks, max_chars)
                        matches = name_matches(text, repaired_candidates, anchor_id, compact=True)
            options[field] = matches
        else:
            options[field] = [[(line, text)] for line in candidates.get(normalize(text), [])]

    # STT is to the left of a matched product name. Use the other occurrence of
    # the same value for quantity only when it is separate and to the right.
    names = options.get(NAME, [])
    if len(names) == 1 and 'stt' in options:
        top = names[0][0][0]
        left = [opt for opt in options['stt'] if opt[0][0].box[2] <= top.box[0] + 1]
        if len(left) == 1:
            options['stt'] = left
            if normalize(eligible['stt']) == normalize(eligible.get('so_luong', '')):
                options['so_luong'] = [opt for opt in options['so_luong'] if opt[0][0].box[0] >= top.box[2] - 1]

    selected = {}
    for field, choices in options.items():
        if len(choices) == 1:
            selected[field] = choices[0]
        else:
            skipped[field] = 'ambiguous_exact_match' if choices else 'no_exact_match'

    owners = Counter(block_id for lines in selected.values() for line, _ in lines for block_id in line.ids)
    for field in list(selected):
        if any(owners[block_id] > 1 for line, _ in selected[field] for block_id in line.ids):
            skipped[field] = 'shared_block'
            del selected[field]
    return selected, skipped


def read_split(data, split):
    trainroot = data / 'training_dataset'
    coco = read_json(trainroot / f'annotations/instances_{split}.json')
    by_image = defaultdict(list)
    for annotation in coco['annotations']:
        require(annotation['category_id'] == 1, 'Unexpected COCO category')
        x, y, width, height = annotation['bbox']
        by_image[annotation['image_id']].append((x, y, x + width, y + height))
    require(len({record['id'] for record in coco['images']}) == len(coco['images']), f'{split}: duplicate COCO id')
    labelroot = data / 'vietnamese_bill'
    for record in sorted(coco['images'], key=lambda image: image['file_name']):
        filename = record['file_name']
        bill = receipt_id(filename)
        annotation = read_json(labelroot / f'annotations/{bill}.json')
        row_file = read_json(labelroot / f'row_dataset/rows/{bill}_rows.json')
        ocr = read_json(labelroot / f'row_dataset/ocr/{bill}_ocr.json')
        require(len(ocr['pages']) == 1 and ocr['pages'][0]['page_index'] == 0, f'{bill}: page count/index')
        page = ocr['pages'][0]['evidence']
        frame = (record['width'], record['height'])
        for doc in (annotation, row_file):
            require(doc['bill_id'] == bill and frame == (doc['image_size']['width'], doc['image_size']['height']),
                    f'{bill}: conflicting image metadata')
        require(frame == (page['image']['width_px'], page['image']['height_px']), f'{bill}: OCR frame')
        require(ocr['ocr_run_id'] == page['ocr_run_id'] == row_file['ocr_run_id'], f'{bill}: OCR run')
        require(row_file['coordinate_format'] == 'xyxy_pixels', f'{bill}: row coordinate format')
        rows = row_file['rows']
        require(sorted(by_image[record['id']]) == sorted(tuple(row['bbox']) for row in rows), f'{bill}: row boxes')
        require(annotation['master_data'] == [row['master_data'] for row in rows], f'{bill}: master_data mismatch')
        require(all(annotation[k] == row_file[k] for k in ('source_parquet', 'source_row', 'source_image')),
                f'{bill}: source metadata mismatch')
        require(len({row['row_index'] for row in rows}) == len(rows), f'{bill}: duplicate row index')
        blocks = {}
        for entry in page['blocks']:
            points = points_from_evidence(entry['polygon'], frame)
            block_id = entry['block_id']
            require(block_id not in blocks, f'{bill}: duplicate OCR block')
            blocks[block_id] = Block(block_id, entry['text'], entry['confidence'], points, bounds(points))
        filepath = trainroot / f'images/{split}/{filename}'
        with Image.open(filepath) as original:
            require(original.size == frame, f'{bill}: source image size mismatch')
            image = original.convert('RGB')
        yield bill, annotation['source_image'], filepath, image, blocks, rows


def process_receipt(split, bill, filepath, image, blocks, rows, output, vocab, review):
    status, samples = [], []
    for row in rows:
        row_tag = f'{bill}-{row["row_index"]:03d}'
        id_list = row['ocr_block_ids']
        require(len(set(id_list)) == len(id_list), f'{row_tag}: duplicate row block')
        row_blocks = [blocks[block_id] for block_id in id_list]
        require([block.text for block in row_blocks] == row['ocr_texts'], f'{row_tag}: inconsistent OCR text evidence')
        inside = blocks_in_row(row, blocks)
        gold = row['master_data']
        require(set(gold) == set(FIELDS) and all(isinstance(v, str) for v in gold.values()),
                f'{row_tag}: unexpected field schema')
        selected, skipped = select_fields(gold, inside, row, vocab, image)
        if row['ambiguous_anchor']:
            skipped.update(dict.fromkeys(selected, 'ambiguous_row_anchor'))
            selected.clear()
        for field in FIELDS:
            field_id = f'{row_tag}-{field}'
            record = dict(id=field_id, split=split, receipt=bill, row_index=row['row_index'],
                          row_bbox=row['bbox'], source_image=filepath.name, field=field, gold_raw=gold[field])
            reviewed = field_id in review['approve']
            if field_id in review['exclude']:
                require(field in selected, f'{field_id}: excluded field was not selected')
                skipped[field] = 'visual_qa_exclusion'
                del selected[field]
                review['matched'].add(field_id)
            if reviewed:
                require(field in REVIEW_PROPOSERS and skipped.get(field) == 'no_exact_match',
                        f'{field_id}: unexpected review approval')
                proposal = REVIEW_PROPOSERS[field](gold[field], row, inside, blocks, image)
                require(proposal is not None, f'{field_id}: review proposal missing')
                require(not any(set(proposal[0].ids) & set(line.ids) for lines in selected.values() for line, _ in lines),
                        f'{field_id}: review would reuse a block assigned to another field')
                selected[field] = [(proposal[0], nfc(gold[field]).strip())]
                del skipped[field]
                review['matched'].add(field_id)
            healthy = []
            for line, transcript in selected.get(field, []):
                polygon = union_polygon([block.points for block in line.blocks])
                if len(transcript) >= 128 or contains_other_ink(line, polygon, blocks.values()):
                    skipped[field] = 'line_overlap_or_too_long'
                    break
                w, h = size(bounds(polygon))
                if h < 6 or w < 3 or w / h > 28:
                    skipped[field] = 'degenerate_or_extreme_crop'
                    break
                crop = crop_polygon(image, polygon)
                if np.ptp(np.asarray(crop.convert('L'))) < 12:
                    skipped[field] = 'very_low_contrast'
                    break
                healthy.append((line, transcript, polygon, crop))

            if field in skipped:
                require(not reviewed, f'{field_id}: reviewed crop failed geometry/contrast checks')
                status.append(dict(record, status=skipped[field], row_ocr_block_ids=id_list))
                continue
            for number, (line, transcript, polygon, crop) in enumerate(healthy, 1):
                sample_id = f'{field_id}-L{number:02d}'
                relative = f'crops/{split}/{bill}/{sample_id}.png'
                path = output / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                crop.save(path)
                prefixes = [block.trimmed_prefix for block in line.blocks if block.trimmed_prefix]
                alignment = ('manual_review' if reviewed else 'visible_index_split' if prefixes else
                             'exact' if normalize(transcript) == line.text else 'spacing_only')
                samples.append(dict(record, id=sample_id, field_id=field_id, crop=relative, transcript=transcript,
                                    crop_size=list(crop.size), line_index=number, line_count=len(healthy),
                                    block_ids=line.ids, polygon=polygon.tolist(), ocr_text=line.text,
                                    alignment=alignment, removed_index_prefix=prefixes,
                                    ocr_min_confidence=min(block.confidence for block in line.blocks),
                                    crop_sha256=sha256(path)))
            status.append(dict(record, status='accepted', line_count=len(healthy)))
    return status, samples


def build(data, output, review_path):
    vocab = set(path_load(POS_MODEL / 'base.yml', yaml.safe_load)['vocab'])
    decisions = read_json(review_path) if review_path else {'approve': {}, 'exclude': {}}
    review = dict(decisions, matched=set())
    output.mkdir(parents=True, exist_ok=False)
    all_receipts = {}
    all_images = {}
    all_sources = {}
    summary = {}
    for split in SPLITS:
        status, samples, receipts = [], [], []
        for bill, source, filepath, image, blocks, rows in read_split(data, split):
            digest = sha256(filepath)
            require(bill not in all_receipts and digest not in all_images and source not in all_sources,
                    f'{split}/{bill}: duplicate bill ID, source ID or image hash')
            all_receipts[bill] = all_images[digest] = all_sources[source] = split
            receipts.append(dict(receipt=bill, file=filepath.name, image_sha256=digest, row_count=len(rows)))
            receipt_status, receipt_samples = process_receipt(split, bill, filepath, image, blocks, rows, output, vocab, review)
            status.extend(receipt_status)
            samples.extend(receipt_samples)
        write_jsonl(output / f'{split}_receipts.jsonl', receipts)
        write_jsonl(output / f'{split}_fields.jsonl', status)
        write_jsonl(output / f'{split}_crops.jsonl', samples)
        with (output / f'{split}.tsv').open('w', encoding='utf-8', newline='\n') as stream:
            for sample in samples:
                stream.write(f'{sample["crop"]}\t{sample["transcript"]}\n')
        summary[split] = dict(images=len(receipts), rows=sum(r['row_count'] for r in receipts), crops=len(samples),
                              multi_line_names=sum(r.get('line_count', 0) > 1 and r['field'] == NAME for r in status),
                              crop_alignment=dict(Counter(r['alignment'] for r in samples)),
                              fields={f: dict(Counter(r['status'] for r in status if r['field'] == f)) for f in FIELDS},
                              crops_manifest_sha256=sha256(output / f'{split}_crops.jsonl'))
        print(split, summary[split], flush=True)
    require(review['matched'] == (decisions['approve'].keys() | decisions['exclude'].keys()), 'Unmatched review decisions')
    write_json(output / 'dataset_summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Create receipt text recognition crops from the supplied Train and Validation.')
    parser.add_argument('--data', type=Path, default=HANDOFF / 'data/processed')
    parser.add_argument('--output', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--review', type=Path, default=ROOT / 'review_decisions.json')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build(args.data, args.output, args.review)
