# Carvana Car Segmentation with a U-Net

A U-Net built from basic PyTorch layers that labels every pixel of a car photo as car or background, trained on the Carvana Image Masking data. The model and the basic training loop follow Uygar Kurt's "UNet-PyTorch" tutorial; this project adds Dice and IoU metrics, best-checkpoint saving, a train/validation/test split by car, and command-line tools for training, evaluation and prediction.

## Problem

Cutting a car out of its background by hand is slow. Carvana, an online car retailer, published studio photos of cars with ground-truth masks as a Kaggle competition so that the cut-out could be automated. The task is binary semantic segmentation: for an RGB image, predict a mask of the same size in which each pixel is 1 (car) or 0 (background).

## Where it is useful

- Background removal for vehicle or product photos taken in a controlled studio.
- A small, readable U-Net to study or to adapt to another binary segmentation task that has image and mask pairs.

This is a learning project. It has only been trained on Carvana's studio photos and has not been tested on any other kind of image.

## Key features

- U-Net written with `nn.Conv2d`, `nn.MaxPool2d` and `nn.ConvTranspose2d` only, with no segmentation library and no pretrained weights (31.0M parameters at the default width).
- Images and masks are paired by file name, and a missing image or mask stops the run with a clear error.
- The data is split by car ID into train, validation and test, so the 16 views of one car never land in different subsets. The split is saved in the checkpoint and in `split.json`.
- Dice and IoU are computed for each image and then averaged.
- The checkpoint with the lowest validation loss is saved together with its config and split, and evaluation, prediction and the example figure all load that checkpoint.
- Tests run on CPU in under a minute on synthetic images, including a small end-to-end training run.

## How it works

```mermaid
flowchart LR
    A[RGB image<br/>3 x 224 x 224] --> B[Encoder<br/>4 x double conv and max pool<br/>64 to 512 channels]
    B --> C[Bottleneck<br/>1024 channels at 14 x 14]
    C --> D[Decoder<br/>4 x transposed conv and double conv<br/>512 to 64 channels]
    B -. skip connections .-> D
    D --> E[1 x 1 conv<br/>one logit per pixel]
    E --> F[Sigmoid above 0.5<br/>car mask]
```

Each encoder step applies two 3x3 convolutions and halves the resolution with max pooling. Each decoder step doubles the resolution with a transposed convolution, concatenates the encoder features of the same resolution (the skip connection) and applies two more convolutions. The skip connections carry the fine edge detail that pooling removes.

| Setting | Value |
|---|---|
| Input | 224 x 224 RGB scaled to [0, 1]; no normalisation, no augmentation |
| Encoder widths / bottleneck | 64, 128, 256, 512 / 1024 |
| Convolutions | 3x3, padding 1, ReLU, no batch normalisation |
| Upsampling | 2x2 transposed convolution |
| Loss | `BCEWithLogitsLoss` |
| Optimiser | AdamW, learning rate 3e-4, PyTorch default weight decay |
| Batch size / epochs | 32 / 2 |
| Split | By car: 80% train, 10% validation, 10% test, seed 42 |
| Checkpoint kept | Lowest validation loss |
| Mask threshold | Probability above 0.5 |

All of these are set in [`configs/default.yaml`](configs/default.yaml). The image size must be a multiple of 16 because the encoder halves it four times.

## Dataset

The training set of the Carvana Image Masking Challenge (Kaggle, 2017). The original notebook read it from the Kaggle dataset `ipythonx/carvana-image-masking-png`, which holds the training images with PNG masks, and its run log reports 5,088 images and 5,088 masks.

File names have the form `<car id>_<view>.jpg`, for example `f8b6f4c39204_12.jpg`, with 16 views per car. 5,088 images therefore correspond to 318 cars, and the default split should give 254 / 32 / 32 cars (4,064 / 512 / 512 images). These split sizes are calculated, not taken from a run; `train` prints the real counts when it starts.

The data is not included here. Download it from Kaggle and check the competition rules and the dataset page for the licence terms before using it. Expected layout:

```
data/carvana/
├── train_images/    f8b6f4c39204_12.jpg, ...
└── train_masks/     f8b6f4c39204_12.png, ...
```

For the competition's own files (`<car id>_<view>_mask.gif`), set `mask_glob: "*.gif"` and `mask_suffix: "_mask"` in the config.

## Results

No results exist yet for the code in this repository. The split, the metrics and the test set were corrected during the refactor (see [Changes from the original notebook](#changes-from-the-original-notebook)) and the model has not been retrained since. To produce test results:

```bash
python -m carvana_unet.train --config configs/default.yaml
python -m carvana_unet.evaluate --checkpoint outputs/best.pt
```

For reference, the original Kaggle run logged these validation numbers over its two epochs (224 x 224 input, two GPUs, about 12 minutes in total):

| Epoch | Train loss | Validation loss | Dice | IoU |
|---|---|---|---|---|
| 1 | 0.2788 | 0.0731 | 0.9293 | 0.8679 |
| 2 | 0.0887 | 0.0612 | 0.9425 | 0.8914 |

These numbers should be read as optimistic and are not comparable with what the corrected code will report:

- The validation set was a random 20% of the images, so it contained other views of cars that were also in the training set.
- The same validation set was used to choose the checkpoint, and there was no separate test set.
- Dice and IoU were computed over all pixels of each batch and averaged over batches, not per image.

## Getting started

Requires Python 3.10 or later. A GPU is strongly recommended for training; the original run took about 12 minutes for two epochs on two Kaggle T4 GPUs.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

```bash
# Train (settings are in configs/default.yaml); writes outputs/best.pt, history.json, split.json
python -m carvana_unet.train --config configs/default.yaml

# Evaluate the best checkpoint on the held-out test cars; writes outputs/test_metrics.json
python -m carvana_unet.evaluate --checkpoint outputs/best.pt

# Segment one image; writes car_mask.png at the size of the input image
python -m carvana_unet.predict car.jpg --checkpoint outputs/best.pt

# Save a figure of image, ground truth and prediction for five test images
python -m carvana_unet.visualize --checkpoint outputs/best.pt --output outputs/examples.png

# Run the tests (synthetic images, no download needed)
pytest
```

`evaluate` and `visualize` read the dataset folders stored in the checkpoint; pass `--image-dir` and `--mask-dir` if the data has moved.

## Project structure

```
carvana-unet-segmentation/
├── README.md
├── NOTICE                      # MIT licence notice for the tutorial code this builds on
├── pyproject.toml
├── configs/default.yaml        # every path and hyperparameter
├── src/carvana_unet/
│   ├── model.py                # DoubleConv, DownSample, UpSample, UNet
│   ├── data.py                 # pairing by file name, split by car, transforms, loaders
│   ├── metrics.py              # per-image Dice and IoU
│   ├── train.py                # training loop and best-checkpoint saving
│   ├── evaluate.py             # scores on the held-out test cars
│   ├── predict.py              # mask for a single image
│   ├── visualize.py            # example figure from the best checkpoint
│   └── utils.py                # config, seeding, checkpoints
├── tests/test_pipeline.py
└── notebooks/carvana_segmentation_unet.ipynb   # cleaned copy of the Kaggle notebook
```

## Changes from the original notebook

What came from where:

- **From the tutorial:** the U-Net architecture, `BCEWithLogitsLoss`, AdamW with learning rate 3e-4, batch size 32, two epochs, and the random 80/20 split with seed 42.
- **Added in my Kaggle notebook:** 224 x 224 input instead of the tutorial's 512 x 512, masks resized with nearest-neighbour interpolation and binarised, Dice and IoU on the validation set, saving the weights with the lowest validation loss, training on two GPUs with `nn.DataParallel`, and a plot of predictions with their scores.
- **Changed in this refactor:** the fixes below. The architecture and the hyperparameters above are unchanged.

| Change | Reason |
|---|---|
| Split by car ID instead of by image | Each car has 16 views. A random image split puts views of the same car in both training and validation, which inflates validation scores. |
| Added a test set (80/10/10 by car instead of 80/20) | The validation set chooses the checkpoint, so its score is biased upward. The test cars are used only for the final score. |
| Images and masks paired by file name, with an error on any mismatch | The notebook sorted the two folders separately. One missing or extra file would have shifted every later pair without any warning. |
| Dice and IoU computed per image, then averaged | The notebook pooled all pixels of a batch, which lets large cars dominate and makes the score depend on the batch size. |
| Losses averaged over images instead of over batches | A short last batch no longer counts as much as a full one. |
| Example figure and evaluation load the saved best checkpoint | The notebook plotted with the model left in memory after the last epoch, which is not always the checkpoint that was saved. |
| Split saved in the checkpoint and in `split.json` | Evaluation uses exactly the images held out at training time. |
| Seeds set for Python, NumPy and PyTorch, including the shuffling order | The notebook seeded only the split. |
| Paths and hyperparameters moved to `configs/default.yaml` | The notebook had Kaggle paths in the code. |
| Clear error when the input size is not a multiple of 16 | The model would otherwise fail inside the decoder with a shape error. |
| `base_channels` setting added (default 64, the original widths) | Lets the tests build a very small model. It does not change the default architecture. |

Layer names in `model.py` are the same as in the notebook, so a state dict saved by the notebook (`best_unet.pth`) has the keys `UNet().load_state_dict` expects. This was checked by key names only; no original weights file was available to load.

The earlier version of this repository followed the tutorial's scripts closely and could not run: `main.py` and `inference.py` imported `UNet` from `unet`, while the file was `Unet.py` and the class `Unet`, and the data paths pointed to a Google Drive folder. Those scripts are replaced by the package here. The image `multi-image-ex-min.png` was removed because it is the tutorial's sample figure, not an output of this project.

## Limitations

- **No measured result for the corrected code.** The only recorded numbers come from the original run, whose validation set shared cars with the training set.
- **Short training.** Two epochs; the validation loss was still falling in the original run.
- **Low resolution.** Photos are squashed to 224 x 224, which changes the aspect ratio and loses thin details such as mirrors and aerials. Predicted masks are scaled back up from that size.
- **Studio photos only.** Every image has one car on the same kind of plain background. The model should not be expected to work on street photos.
- **Plain training recipe.** No augmentation, no input normalisation, no batch normalisation, no learning-rate schedule, and binary cross-entropy loss only. The 0.5 threshold was not tuned.
- **Not an original architecture.** The model follows the tutorial and the U-Net paper closely.

## Next steps

- Retrain with the car-level split and record the test Dice and IoU here.
- Train for longer with a learning-rate schedule and early stopping on validation loss.
- Add horizontal flips and small scale changes as augmentation.
- Try a combined Dice and binary cross-entropy loss, and batch normalisation in the convolution blocks.
- Train at a higher resolution that keeps the aspect ratio.

## Source

Refactored from my Kaggle notebook, [Carvana_Segmentation_UNET](https://www.kaggle.com/code/maramkhalid67/carvana-segmentation-unet).

Credits:

- Uygar Kurt, "UNet-PyTorch" repository ([github.com/uygarkurt/UNet-PyTorch](https://github.com/uygarkurt/UNet-PyTorch), MIT licence) and its video tutorial "Implement and Train U-NET From Scratch for Image Segmentation - PyTorch". The model code and the basic training loop are adapted from it; see [`NOTICE`](NOTICE).
- Olaf Ronneberger, Philipp Fischer and Thomas Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation", 2015.
- Carvana Image Masking Challenge, Kaggle, 2017, for the data.

## Licence

Released under the [MIT License](LICENSE). The parts adapted from the UNet-PyTorch tutorial keep their own MIT notice in [NOTICE](NOTICE).
