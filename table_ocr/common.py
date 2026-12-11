import hashlib
import json
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HANDOFF = ROOT.parent
BUNDLE = HANDOFF / 'models/ocr/HEADER-CHECKPOINT-PRIMARY'
POS_MODEL = BUNDLE / 'models/vietocr-pos'
OFFICIAL_WEIGHTS = ROOT / 'pretrained/vgg-seq2seq.pth'
OFFICIAL_URL = 'https://github.com/pbcquoc/vietocr/releases/download/v0.3.2/vgg-seq2seq.pth'
FIELDS = ('stt', 'ten_dich_vu', 'don_vi_tinh', 'so_luong', 'don_gia', 'thanh_tien')
NAME = 'ten_dich_vu'
NUMERIC_FIELDS = {'stt', 'so_luong', 'don_gia', 'thanh_tien'}
SPLITS = ('train', 'val')


def read_json(path):
    return path_load(path, json.load)


def path_load(path, loader):
    with path.open(encoding='utf-8-sig') as stream:
        return loader(stream)


def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def nfc(text):
    return unicodedata.normalize('NFC', text)


def normalize(text):
    return ' '.join(nfc(text).split())


def name_key(text):
    return normalize(text).casefold()


def ratio(n, d):
    return n / d if d else None


def receipt_id(filename):
    match = re.fullmatch(r'viet_(bill_\d+)\.png', filename)
    if not match:
        raise ValueError(f'Unexpected receipt filename: {filename}')
    return match[1]
