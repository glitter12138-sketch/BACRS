# BACRS

BACRS trains a SwinIR–FlexiViT leukocyte classifier with two auxiliary readouts. The entrance readout corrects the bicubic reference scores, and the middle readout refines the entrance prediction. Inference uses the restoration network and final classifier.

## Environment and initialization

Use Python 3.10 or later. Install the training dependencies with `python -m pip install -r requirements.txt`. The study used PyTorch 2.7.1, torchvision 0.22.1 and timm 1.0.22. The model constructor is `bacrs_model:build`. SwinIR is included under its [Apache 2.0 license](SwinIR_LICENSE).

Download the [FlexiViT-small ImageNet-1K weights](https://huggingface.co/timm/flexivit_small.600ep_in1k) and the [fourfold lightweight SwinIR-S DIV2K weights](https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth). The relative filenames in `initialization.json` are `weights/FlexiViT-small.safetensors` and `weights/SwinIR-S_x4.pth`. The FlexiViT file is the upstream `model.safetensors`. A trained classifier checkpoint contains the parameters needed for testing and single-cell inference.

## Images and partitions

Use `splits/raabin.csv` with the double-labeled crops from [Raabin Health Data](https://raabindata.com/) and cite [Kouzehkanan et al.](https://doi.org/10.1038/s41598-021-04426-x). Each row identifies one crop, its class and partition. The training rows also specify the held-out reference fold. The five seeds share these assignments. For the in-house images and corresponding manifest, contact Ruining Huang at hrn@hit.edu.cn. PBC images are available from [Mendeley Data](https://doi.org/10.17632/snkd93bnjr.1). Obtain the upstream partitions under the [WBCAtt terms](https://rose1.ntu.edu.sg/dataset/WBCAtt/) and request the study manifest from the corresponding author subject to those terms. Portions of the research used the WBCAtt annotations made available by the ROSE Lab at Nanyang Technological University, Singapore.

The example uses Raabin-WBC and training seed 42. Place the authorized images in `images/raabin` and run each command from the directory containing `bacrs_train_infer.py`. The bind command retains the manifest row order and writes relative image names for local use.

```sh
python bacrs_train_infer.py bind --dataset raabin --split-file splits/raabin.csv --images images/raabin --out lists/raabin
python bacrs_train_infer.py oof --dataset raabin --train lists/raabin/train.csv --seed 42 --output runs/raabin_42_oof.npz
python bacrs_train_infer.py fit --dataset raabin --train lists/raabin/train.csv --seed 42 --method bacrs --oof-cache runs/raabin_42_oof.npz --output runs/raabin_42_bacrs.pt
python bacrs_train_infer.py test --dataset raabin --test lists/raabin/Test-A.csv --checkpoint runs/raabin_42_bacrs.pt --metrics runs/raabin_42_metrics.json
python bacrs_train_infer.py infer --dataset raabin --image example_cell.png --input crop --checkpoint runs/raabin_42_bacrs.pt
```

The in-house development split is `dev`. PBC uses `val` and `test`. For PBC, fit reads `val.csv` beside the training CSV, or accepts `--val` explicitly. The epoch-30 checkpoint is evaluated on the test cells. Testing reports separate clean and blurred scores and their equal-weight mean. Probabilities are reported in NEU, LYM, MON, EOS, BAS order.

## Training objectives

The seed values are 42, 437, 20261021, 3407 and 20261121. Use a separate reference cache for each dataset and training seed.

| Methods for `fit --method` | Inputs |
| --- | --- |
| `bacrs`, `par`, `clark`, `bicubic-bacrs`, `frozen-bacrs` | Training manifest and the corresponding out-of-fold cache |
| `swinir-vit`, `bicubic-vit`, `ds`, `ser`, `dts-adapted`, `focal-ds` | Training manifest |

For Clark fusion, the reference probabilities are smoothed with ε = 0.1 before their centered log scores are added to the final logits during training. Inference uses the final logits alone. Focal DS applies a focusing exponent of 2 to the final and two auxiliary classification losses. The BACRS sensitivity settings are selected with `--epsilon`, `--middle-depth` and `--lambda-max`. `additional_training_settings.csv` gives the settings for each of the 95 supplementary fits. `study_settings.json` lists the common training settings and native class orders.

## Results

The [results directory](results/) contains the CSVs for Supplementary Tables S1–S13. Table S1 gives the five paired scores for ordinary training and BACRS. Table S3 gives the four other main objectives. The three-dataset reference-fold counts in Table S14 are in [splits/fold_counts.csv](splits/fold_counts.csv).

Table S5 reports five paired training seeds under both input conditions for each dataset. The PBC confusion counts reproduce the Table S1 scores after averaging both conditions. The in-house and Raabin-WBC counts are a separate descriptive analysis. For both datasets, the BACRS macro-F1 scores calculated from the counts for seeds 42 and 437 differ from Table S1. Use Table S1 for the primary comparisons and Table S5 for class-specific recall.

From the repository root, use Python 3.10 or later with NumPy. These commands print the primary comparison, class-specific metrics in Table S5, the twelve component comparisons, the additional controls, the sensitivity analysis and the class recalls in Table S11.

~~~sh
python analysis/analyze_results.py --data-dir results --section primary
python analysis/analyze_results.py --data-dir results --section classifications
python analysis/analyze_results.py --data-dir results --section components
python analysis/analyze_results.py --data-dir results --section control_differences
python analysis/analyze_results.py --data-dir results --section sensitivity_contrasts
python analysis/analyze_results.py --data-dir results --section inhouse_control_recall
~~~

Omit the section argument to print all result groups. Figures 6 and 7 use the 60 condition-specific confusion matrices in Table S5. The columns show Raabin-WBC Test-A, the in-house development split and the PBC test set. Rows show downsampling alone and downsampling with Gaussian blur. For each method and seed, the script normalizes each annotated class to 100%. Figure 6 averages the five BACRS matrices. Figure 7 averages the five within-seed differences (BACRS minus standard training) in percentage points. Both figures use the same five seeds in each panel. The script checks the class counts in Table 1 before plotting.

Install Matplotlib and run the script from the repository root.

~~~sh
python analysis/plot_pbc.py --data-dir results --output-dir figures --formats pdf svg png
~~~
