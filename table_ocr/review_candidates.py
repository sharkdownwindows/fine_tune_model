import argparse
from pathlib import Path

from PIL import ImageFont

from .build_dataset import REVIEW_PROPOSERS, blocks_in_row, read_split
from .common import HANDOFF, NAME, ROOT, nfc, read_jsonl, write_json
from .geometry import crop_polygon
from .qa import contact_sheet


def render(data, dataset, output, split, field, font_path, limit):
    font = ImageFont.truetype(str(font_path), 13) if font_path else ImageFont.load_default(size=13)
    excluded = {row['id'] for row in read_jsonl(dataset / f'{split}_fields.jsonl')
                if row['status'] == 'no_exact_match' and row['field'] == field}
    output.mkdir(parents=True, exist_ok=False)
    (output / 'crops').mkdir()
    proposals = []
    for bill, _, _, image, blocks, rows in read_split(data, split):
        if limit and len(proposals) >= limit:
            break
        for row in rows:
            field_id = f'{bill}-{row["row_index"]:03d}-{field}'
            if field_id not in excluded:
                continue
            transcript = nfc(row['master_data'][field]).strip()
            proposal = REVIEW_PROPOSERS[field](transcript, row, blocks_in_row(row, blocks), blocks, image)
            if proposal is None:
                continue
            line, polygon = proposal
            crop = crop_polygon(image, polygon)
            if crop.height < 6 or crop.width / crop.height > 28:
                continue
            relative = f'crops/{field_id}.png'
            crop.save(output / relative)
            proposals.append(dict(id=field_id, transcript=transcript, alignment='proposal', crop=relative,
                                  evidence_text=line.text, block_ids=line.ids, polygon=polygon.tolist()))
    for index in range(0, len(proposals), 20):
        contact_sheet(proposals[index:index + 20], output, output / f'proposal_{index // 20 + 1:02d}.png', font)
    write_json(output / 'proposals.json', proposals)
    print(f'{split}: {len(proposals)} proposals', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render visually reviewable single-line text proposals.')
    parser.add_argument('--data', type=Path, default=HANDOFF / 'data/processed')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--split', choices=('train', 'val'), required=True)
    parser.add_argument('--field', choices=REVIEW_PROPOSERS, default=NAME)
    parser.add_argument('--font', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    render(args.data, args.dataset, args.output, args.split, args.field, args.font, args.limit)
