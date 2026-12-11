import re
from collections import defaultdict
from decimal import Decimal

from .common import FIELDS, NAME, NUMERIC_FIELDS, name_key, normalize, ratio


def edit_distance(reference, prediction):
    previous = list(range(len(prediction) + 1))
    for index, ref in enumerate(reference, 1):
        current = [index]
        for column, hyp in enumerate(prediction, 1):
            current.append(min(previous[column] + 1, current[-1] + 1,
                               previous[column - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def integer_digits(text):
    if re.fullmatch(r'[0-9]+', text):
        return text
    match = re.fullmatch(r'[0-9]{1,3}([., ])[0-9]{3}(?:\1[0-9]{3})*', text)
    return text.replace(match[1], '') if match else None


def number(text, field):
    text = normalize(text)
    if field == 'stt':
        return Decimal(text) if re.fullmatch(r'[0-9]+', text) else None
    if field == 'so_luong':
        if re.fullmatch(r'[+-]?[0-9]+(?:[.,][0-9]+)?', text):
            return Decimal(text.replace(',', '.'))
        return None
    if field not in NUMERIC_FIELDS:
        return None
    text = re.sub(r'\s*(?:VNĐ|VND|[đ₫])$', '', text, flags=re.IGNORECASE)
    sign = ''
    if text.startswith(('+', '-')):
        sign, text = text[0], text[1:]
    digits = integer_digits(text)
    if digits is not None:
        return Decimal(sign + digits)
    decimal = re.fullmatch(r'(.+)([.,])([0-9]+)', text)
    if decimal:
        integral, separator, fraction = decimal.groups()
        digits = integer_digits(integral)
        if digits is not None and separator not in integral:
            return Decimal(sign + digits + '.' + fraction)
    return None


def score(rows, reference_key):
    size = len(rows)
    char_errors = char_total = word_errors = word_total = exact = 0
    numeric_total = numeric_correct = numeric_unparseable_gold = 0
    for row in rows:
        reference, prediction = normalize(row[reference_key]), normalize(row['prediction'])
        words_ref, words_pred = reference.split(), prediction.split()
        char_errors += edit_distance(reference, prediction)
        char_total += len(reference)
        word_errors += edit_distance(words_ref, words_pred)
        word_total += len(words_ref)
        exact += reference == prediction
        if row['field'] in NUMERIC_FIELDS:
            ref_value = number(reference, row['field'])
            if ref_value is None:
                numeric_unparseable_gold += 1
            else:
                numeric_total += 1
                numeric_correct += ref_value == number(prediction, row['field'])
    return dict(samples=size, cer=ratio(char_errors, char_total), wer=ratio(word_errors, word_total),
                exact_match=ratio(exact, size), numeric_accuracy=ratio(numeric_correct, numeric_total),
                char_errors=char_errors, reference_chars=char_total, word_errors=word_errors,
                reference_words=word_total, exact_matches=exact, numeric_correct=numeric_correct,
                numeric_eligible=numeric_total, numeric_unparseable_gold=numeric_unparseable_gold)


def group_scores(rows, reference_key):
    return {key: score(rows if key == 'overall' else [r for r in rows if r['field'] == key], reference_key)
            for key in ('overall', *FIELDS)}


def field_predictions(crop_predictions, validation_fields, all_train_names, accepted_train_names):
    by_field = defaultdict(list)
    for crop in crop_predictions:
        by_field[crop['field_id']].append(crop)
    result = []
    for field in validation_fields:
        if field['status'] == 'empty_gold':
            continue
        lines = sorted(by_field.pop(field['id'], []), key=lambda row: row['line_index'])
        if field['status'] == 'accepted' and [r['line_index'] for r in lines] != list(range(1, field['line_count'] + 1)):
            raise ValueError(f'Missing or repeated predictions for {field["id"]}')
        if field['status'] != 'accepted' and lines:
            raise ValueError(f'Unexpected predictions for {field["id"]}')
        value = name_key(field['gold_raw'])
        result.append(dict(field, prediction=' '.join(line['prediction'] for line in lines),
                           line_ids=[line['id'] for line in lines],
                           name_seen_in_source_train=value in all_train_names if field['field'] == NAME else None,
                           name_seen_in_training_crops=value in accepted_train_names if field['field'] == NAME else None))
    if by_field:
        raise ValueError('Unexpected field IDs in predictions')
    return result


def summarize(crop_predictions, fields):
    accepted = [row for row in fields if row['status'] == 'accepted']
    n_all = {f: sum(row['field'] == f for row in fields) for f in FIELDS}
    n_scored = {f: sum(row['field'] == f for row in accepted) for f in FIELDS}
    unseen = [row for row in accepted if row['name_seen_in_source_train'] is False]
    all_unseen = sum(row['name_seen_in_source_train'] is False for row in fields)
    return dict(
        field_metrics=group_scores(accepted, 'gold_raw'),
        crop_metrics=group_scores(crop_predictions, 'transcript'),
        unseen_product_names=score(unseen, 'gold_raw'),
        seen_product_names=score([row for row in accepted if row['name_seen_in_source_train']], 'gold_raw'),
        unseen_in_training_crops=score([row for row in accepted if row['name_seen_in_training_crops'] is False], 'gold_raw'),
        multiline_product_names=score([row for row in accepted if row['field'] == NAME and row['line_count'] > 1], 'gold_raw'),
        coverage={f: dict(scored=n_scored[f], nonempty=n_all[f], fraction=ratio(n_scored[f], n_all[f])) for f in FIELDS},
        unseen_name_coverage=dict(scored=len(unseen), nonempty=all_unseen, fraction=ratio(len(unseen), all_unseen)),
        available_crop_pipeline_metrics=group_scores(fields, 'gold_raw'),
    )
