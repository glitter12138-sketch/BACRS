# BACRS

Training and evaluation tools for five-class leukocyte classification.

## Setup

Use Python 3.10 or later and run `python -m pip install -r requirements.txt`.
Supply separate training and test CSVs with columns `path,label`. Image paths are relative to the CSV. Labels are `NEU`, `LYM`, `BAS`, `MON`, and `EOS`. For three-fold reference training, add a `group` column or an assigned `fold` (0–2). Optional columns are `id` for prediction output and `cache_index` for the training view schedule.

## Model interface

Pass an importable factory such as `my_model:build`. It receives a dictionary with `method`, `seed`, and `stage` (`train` or `test`) and returns a PyTorch module. Use `--model-config settings.json` for factory-specific settings, including initialization weights.

The module takes RGB tensors of shape `[B, 3, 56, 56]` and returns a dictionary with `logits` in the label order above. SwinIR training also uses `sr` at 224 × 224. With `auxiliary=True`, BACRS reads `rA` and `rB`. DTS reads `dts_logits` of shape `[12, B, 5]`. Use the module names `sr`, `vit`, and `aux_heads` for optimizer groups. Testing builds the corresponding `swinir-vit` or `bicubic-vit` frontend.

## Run

```bash
python train.py oof --factory my_model:build --train train.csv --seed 42 --output runs/oof.npz
python train.py fit --factory my_model:build --train train.csv --seed 42 --method bacrs --oof-cache runs/oof.npz --output runs/bacrs.pt
python test.py --factory my_model:build --test test.csv --checkpoint runs/bacrs.pt --metrics runs/metrics.json --predictions runs/predictions.csv
```

Training defaults to 30 epochs. Testing reports clean and blurred scores, their equal-weight mean, per-class metrics, and confusion matrices. Run `python train.py fit --help` for the comparison methods and time-budget option.
