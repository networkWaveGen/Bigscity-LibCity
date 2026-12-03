# Model weights and training state

| File | Contents | Use |
| --- | --- | --- |
| best.pt | Model state_dict, including registered buffers | `run_model.py evaluate --checkpoint ...` |
| last.pt | Model, optimizer, scheduler, AMP, training progress, early stopping, best weights and random states | `run_model.py train --resume ...` |

Weights use ordinary PyTorch state_dict loading. File extensions are unrestricted.
Resume restores training state without comparing configuration or source-file versions.
When changing data, clear the relevant cache or set `data.cache` to `false`.
