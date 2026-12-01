"""Validation list helpers."""

import hashlib
import os
import os.path as osp


def load_val_paths(val_list):
    with open(val_list) as f:
        return [line.strip() for line in f if line.strip()]


def password_seed(rel_path):
    h = hashlib.md5(rel_path.encode()).hexdigest()
    return int(h[:8], 16)


def image_slug(rel_path):
    base = osp.splitext(osp.basename(rel_path))[0]
    parent = osp.basename(osp.dirname(rel_path))
    if parent in ('', '.'):
        return base
    return '%s_%s' % (parent, base)


def _dataset_roots(data_root):
    """Per-dataset roots; override via env for wy_projects layout."""
    wy_datasets = '/mnt/data/wy_projects/datasets'
    return {
        'casia': osp.join(data_root, 'CASIA-WebFace'),
        'lfw': os.environ.get('CHAOS_LFW_ROOT', osp.join(wy_datasets, 'LFW_test')),
        'ffhq': os.environ.get('CHAOS_FFHQ_ROOT', osp.join(wy_datasets, 'ffhq')),
        'celeba': os.environ.get(
            'CHAOS_CELEBA_ROOT', osp.join(wy_datasets, 'CelebA_Test', 'hq')),
    }


def infer_dataset(val_list, rel_path):
    """Infer dataset from val list filename or relative path pattern."""
    name = osp.basename(val_list).lower()
    if 'lfw' in name:
        return 'lfw'
    if 'ffhq' in name:
        return 'ffhq'
    if 'celeba' in name:
        return 'celeba'
    if 'standard' in name or 'casia' in name or 'advisor' in name or 'front' in name:
        return 'casia'
    rel = rel_path.replace('\\', '/')
    if rel.endswith('.jpg') and '/' in rel:
        return 'casia'
    if rel.endswith('.png') and rel[0].isdigit():
        return 'ffhq'
    return 'lfw'


def resolve_val_path(data_root, rel, dataset=None, val_list=None):
    rel = rel.replace('\\', '/')
    if dataset is None:
        dataset = infer_dataset(val_list or '', rel)
    roots = _dataset_roots(data_root)
    if dataset not in roots:
        raise ValueError('unknown dataset: %s' % dataset)
    return osp.abspath(osp.join(roots[dataset], rel))


def resolve_casia_path(data_root, rel):
    return resolve_val_path(data_root, rel, dataset='casia')
