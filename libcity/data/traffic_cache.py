"""Reuse unscaled atomic traffic arrays without caching split-dependent windows."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from zipfile import BadZipFile

import numpy as np


FIELDS = ('history', 'target', 'known', 'clock', 'intervals', 'graph', 'known_indices')


def prepare_arrays(data, build, logger=None, *, namespace=None, fields=FIELDS):
    if not data['cache']:
        return build(), dict(status='disabled', path=None)
    parameters = dict(version=1, root=str((Path(data['data_dir']) / data['dataset']).resolve()),
                      features=data['features'], graph=data['graph'])
    if namespace is not None:
        parameters['adapter'] = namespace
    key = hashlib.sha256(json.dumps(parameters, sort_keys=True).encode()).hexdigest()[:24]
    folder = Path(data['cache_dir']) / 'traffic-raw-v1'
    path = folder / (key + '.npz')
    if path.is_file():
        try:
            with np.load(path) as archive:
                arrays = {name: archive[name] for name in fields}
            if logger:
                logger.info('Reused atomic traffic cache: %s', path)
            return arrays, dict(status='hit', path=str(path.resolve()))
        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
            if logger:
                logger.warning('Rebuilding unreadable traffic cache %s: %s', path, error)
    arrays = build()
    folder.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, **arrays)
        # Readers see either the previous complete file or this complete replacement.
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    if logger:
        logger.info('Saved atomic traffic cache: %s', path)
    return arrays, dict(status='miss', path=str(path.resolve()))
