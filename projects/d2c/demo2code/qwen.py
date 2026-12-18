"""Qwen3.5 processor adapter: real pixels, locked image budget, and completion-only labels.

Each row is one deployment request using NativeRUA's native `python(code)`
tool protocol, derived from its parent episode. Image pixel limits are enforced
identically in both `QwenCompletionCollator` and `validate` (`qwen-check`).
"""
import ast
import copy
import hashlib
import json
import re
from pathlib import Path

from .dataset import rows, write, python_code, TARGET_FORMAT, PLAIN_CODE_FORMAT

DEFAULT_MIN_PIXELS = 65536
DEFAULT_MAX_PIXELS = 262144


def configure_processor_pixels(processor, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS):
    """Lock Qwen VL visual area bounds on the processor so training and check match."""
    if min_pixels <= 0 or max_pixels < min_pixels:
        raise ValueError('Invalid visual pixel budget bounds')
    expected = {'shortest_edge': int(min_pixels), 'longest_edge': int(max_pixels)}
    img_proc = getattr(processor, 'image_processor', None)
    if img_proc is not None:
        img_proc.size = dict(expected)
        if hasattr(img_proc, 'min_pixels'):
            img_proc.min_pixels = int(min_pixels)
        if hasattr(img_proc, 'max_pixels'):
            img_proc.max_pixels = int(max_pixels)
    return expected


def verify_processor_pixels(processor, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS):
    img_proc = getattr(processor, 'image_processor', None)
    if img_proc is None:
        raise ValueError('Processor has no image_processor')
    size = getattr(img_proc, 'size', None) or {}
    if int(size.get('shortest_edge', -1)) != int(min_pixels) or int(size.get('longest_edge', -1)) != int(max_pixels):
        raise ValueError(
            f"Processor image_processor.size {size} does not match locked pixel budget "
            f"({min_pixels}..{max_pixels}); call configure_processor_pixels or use QwenCompletionCollator"
        )


def materialize(messages, base):
    from PIL import Image
    messages = copy.deepcopy(messages)
    for m in messages:
        if isinstance(m.get('content'), list):
            for p in m['content']:
                if p.get('type') == 'image':
                    path = (Path(base) / p['path']).resolve()
                    if p.get('sha256') and hashlib.sha256(path.read_bytes()).hexdigest() != p['sha256']:
                        raise ValueError('Training image checksum mismatch')
                    with Image.open(path) as image:
                        p['image'] = image.convert('RGB').copy()
                    p.pop('path', None)
                    p.pop('sha256', None)
        elif isinstance(m.get('content'), str):
            m['content'] = [{'type': 'text', 'text': m['content']}] if m['content'] else []
        elif m.get('content') is None:
            m['content'] = []
        for tc in m.get('tool_calls') or ():
            fn = tc.get('function') if isinstance(tc, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get('arguments'), str):
                fn['arguments'] = json.loads(fn['arguments'])
    return messages


def encode(row, base, processor, max_length=32768, *,
           min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS):
    verify_processor_pixels(processor, min_pixels=min_pixels, max_pixels=max_pixels)
    prompt = materialize(row['prompt'], base)
    full = prompt + materialize(row['completion'], base)
    fmt = row.get('target_format', TARGET_FORMAT)
    options = dict(tokenize=True, return_dict=True, return_tensors='pt')
    if fmt != PLAIN_CODE_FORMAT:
        if not row.get('tools'):
            raise ValueError(f"{row['id']}: native {TARGET_FORMAT} requires NativeRUA tools schema")
        options['tools'] = row['tools']
    elif row.get('tools'):
        options['tools'] = row['tools']

    prefix = processor.apply_chat_template(
        prompt, add_generation_prompt=True, enable_thinking=row['with_reasoning'], **options
    )
    encoded = processor.apply_chat_template(full, add_generation_prompt=False, **options)
    ids = encoded['input_ids']
    n = prefix['input_ids'].shape[1]
    if ids.shape[1] > max_length:
        raise ValueError(f"{row['id']}: {ids.shape[1]} tokens exceed {max_length}; do not truncate evidence")
    if not ids[0, :n].equal(prefix['input_ids'][0]):
        raise ValueError('Chat-template prefix differs; refusing an incorrect loss boundary')
    if n >= ids.shape[1]:
        raise ValueError('No supervised completion tokens')
    labels = ids.clone()
    labels[:, :n] = -100
    encoded['labels'] = labels
    target = processor.tokenizer.decode(ids[0, n:], skip_special_tokens=False)
    response = row['completion'][0]
    expected = python_code(response)
    if fmt == PLAIN_CODE_FORMAT:
        target_plain = processor.tokenizer.decode(ids[0, n:], skip_special_tokens=True)
        actual = re.sub(r'<think>.*?</think>\s*', '', target_plain, flags=re.S).strip()
        if actual.startswith('```'):
            lines = actual.splitlines()
            if lines and lines[0].strip().startswith('```'):
                lines = lines[1:]
            if lines and lines[-1].strip() == '```':
                lines = lines[:-1]
            actual = '\n'.join(lines).strip()
        if actual != expected.strip():
            raise ValueError('Serialized plain Python failed exact round-trip')
        actual_codes = [actual]
    else:
        actual_codes = re.findall(r'<function=python>\s*<parameter=code>\n(.*?)\n</parameter>', target, re.S)
        if actual_codes != [expected]:
            raise ValueError('Serialized Python tool call failed exact round-trip')
    for code in actual_codes:
        ast.parse(code)
    rationale = response.get('reasoning_content', '')
    if row['with_reasoning'] and (not rationale or rationale not in target):
        raise ValueError('Reasoning was dropped from the supervised target')
    image_count = sum(
        p.get('type') == 'image'
        for m in prompt if isinstance(m.get('content'), list)
        for p in m['content']
    )
    grid = encoded.get('image_grid_thw')
    if image_count and ('pixel_values' not in encoded or grid is None or len(grid) != image_count):
        raise ValueError('Image placeholders were not expanded to actual pixels')
    image_token = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    if (labels[ids == image_token] != -100).any():
        raise ValueError('Image tokens must not be supervised')
    return encoded, {
        'id': row['id'],
        'tokens': int(ids.shape[1]),
        'prompt_tokens': n,
        'supervised_tokens': int((labels != -100).sum()),
        'images': image_count,
        'pixel_shape': list(encoded['pixel_values'].shape) if image_count else None,
        'python_round_trip': True,
        'target_format': fmt,
        'reasoning_supervised': row['with_reasoning'],
    }


class QwenCompletionCollator:
    """Batch-size-one collator locking the exact image pixel budget used in qwen-check."""

    def __init__(self, processor, base, max_length=32768,
                 min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS):
        self.processor = copy.deepcopy(processor)
        self.base = base
        self.max_length = max_length
        self.min_pixels = int(min_pixels)
        self.max_pixels = int(max_pixels)
        configure_processor_pixels(self.processor, min_pixels=self.min_pixels, max_pixels=self.max_pixels)

    def __call__(self, features):
        if len(features) != 1:
            raise ValueError('Use per-device batch_size=1 and gradient accumulation')
        return encode(
            features[0],
            self.base,
            self.processor,
            self.max_length,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
        )[0]


def validate(dataset, processor_path, output, max_length=32768,
             pixel_budget=DEFAULT_MAX_PIXELS, min_pixels=DEFAULT_MIN_PIXELS):
    from transformers import AutoProcessor
    import transformers
    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
    size_cfg = configure_processor_pixels(processor, min_pixels=min_pixels, max_pixels=pixel_budget)
    checked = []
    for row in rows(dataset):
        _, report = encode(row, Path(dataset).parent, processor, max_length,
                           min_pixels=min_pixels, max_pixels=pixel_budget)
        checked.append(report)
    if not checked:
        raise ValueError('Empty training data')
    template = processor.chat_template
    report = {
        'model': 'Qwen/Qwen3.5-9B',
        'transformers': transformers.__version__,
        'dataset_sha256': hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
        'template_sha256': hashlib.sha256(template.encode()).hexdigest(),
        'processor_path': str(processor_path),
        'max_length': max_length,
        'image_size': size_cfg,
        'samples': checked,
        'weights_loaded': False,
        'optimizer_steps': 0,
        'label_policy': 'All prompt/system/user/image/history/tool-result tokens = -100; only current assistant completion is supervised.',
    }
    write(output, report)
    return report
