import sys
from collections import defaultdict

import numpy as np
import torch
import yaml
from PIL import Image

from .common import BUNDLE, POS_MODEL, path_load
from .geometry import crop_polygon


sys.path.insert(0, str(BUNDLE / 'source-goc'))
from vietocr.tool.translate import build_model, process_image, resize


def config_for(device):
    config = path_load(POS_MODEL / 'base.yml', yaml.safe_load)
    config.update(path_load(POS_MODEL / 'vgg-seq2seq.yml', yaml.safe_load))
    config['cnn']['pretrained'] = False
    config['device'] = str(device)
    return config


class TableRecognizer:
    """Recognize one isolated line per RGB crop, or ordered polygons from a page."""

    def __init__(self, weights, device='cpu'):
        self.device = torch.device(device)
        config = config_for(device)
        self.model, self.vocab = build_model({**config, 'device': 'cpu'})
        state = torch.load(weights, map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        layout = config['dataset']
        self.layout = (layout['image_height'], layout['image_min_width'], layout['image_max_width'])

    def width(self, dimensions):
        return resize(*dimensions, *self.layout)[0]

    def tensor(self, images):
        pixels = np.stack([process_image(image, *self.layout) for image in images])
        return torch.as_tensor(pixels, dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def read_features(self, features, max_tokens=129):
        seq = self.model.transformer
        memory = seq.forward_encoder(features)
        token = torch.full((1, features.shape[1]), self.vocab.go, device=self.device, dtype=torch.long)
        finished = torch.zeros_like(token[0], dtype=torch.bool)
        tokens = [token[0]]
        probabilities = []
        for _ in range(max_tokens):
            logits, memory = seq.forward_decoder(token, memory)
            values, ids = logits[:, -1, :].softmax(dim=-1).max(dim=-1)
            tokens.append(ids)
            probabilities.append(values)
            finished |= ids == self.vocab.eos
            if finished.all():
                break
            token = ids.unsqueeze(0)
        token_lists = torch.stack(tokens).T.tolist()
        value_lists = torch.stack(probabilities).T.tolist()
        result = []
        for ids, values in zip(token_lists, value_lists):
            eos = ids.index(self.vocab.eos) if self.vocab.eos in ids else len(ids)
            char_probs = [prob for char, prob in zip(ids[1:eos], values) if char > 3]
            result.append(dict(prediction=self.vocab.decode(ids).strip(),
                               mean_token_prob=sum(char_probs) / len(char_probs) if char_probs else None,
                               hit_decode_limit=eos == len(ids)))
        return result

    @torch.inference_mode()
    def recognize(self, crops, batch_size=16):
        self.model.eval()
        groups = defaultdict(list)
        for index, crop in enumerate(crops):
            groups[self.width(crop.size)].append(index)
        result = [None] * len(crops)
        for group in groups.values():
            for offset in range(0, len(group), batch_size):
                indices = group[offset:offset + batch_size]
                batch = self.tensor([crops[index] for index in indices])
                for index, prediction in zip(indices, self.read_features(self.model.cnn(batch))):
                    result[index] = prediction
        return result

    def read_field(self, image, polygons):
        if not isinstance(image, Image.Image):
            raise TypeError('Expected a PIL image in the original receipt frame')
        crops = [crop_polygon(image.convert('RGB'), polygon) for polygon in polygons]
        lines = self.recognize(crops)
        return dict(text=' '.join(line['prediction'] for line in lines), lines=lines)
