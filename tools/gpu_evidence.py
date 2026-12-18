"""Separate measured read-only driver bookkeeping from task GPU allocations."""
import hashlib
import json
from pathlib import Path


def load_baseline(path=None):
    if path is None:
        return {}, None
    raw = Path(path).read_bytes()
    evidence = json.loads(raw)
    if evidence.get('schema') != 'nativerua.driver-enumeration-baseline/v1':
        raise ValueError('Unknown GPU baseline schema')
    if evidence.get('operation') != 'VkInstance-enumerate-properties-without-VkDevice':
        raise ValueError('Baseline must come from the independent read-only control probe')
    limits = evidence['graphics_only_max_MiB']
    if not limits or any(not key.startswith('GPU-') or not 0<float(value)<=6 for key,value in limits.items()):
        raise ValueError('Only the explicitly measured small graphics-only baseline is admitted')
    return limits, {'path':str(Path(path).resolve()),'sha256':hashlib.sha256(raw).hexdigest(),
                    'evidence':evidence}


def classify_allocations(rows, allowed, baseline):
    classified, forbidden = [], []
    for original in rows:
        row = dict(original)
        ident = row.get('gpu_uuid',row.get('uuid'))
        if ident in allowed:
            row['classification'] = 'task_device'
        else:
            memory = str(row.get('memory',row.get('used_memory','')))
            try:
                used = float(memory.removesuffix(' MiB'))
            except ValueError:
                used = float('inf')
            if row.get('type') == 'G' and ident in baseline and 0<=used<=baseline[ident]:
                row['classification'] = 'measured_driver_enumeration_baseline'
            else:
                row['classification'] = 'forbidden'
                forbidden.append(row)
        classified.append(row)
    return classified, forbidden
