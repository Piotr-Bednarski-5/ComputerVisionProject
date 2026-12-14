# Facial Emotion Recognition on FER2013

I trained and compared eight image classifiers on FER2013, from a small CNN up to MobileNetV3, to see how much augmentation, class weights, network depth and ImageNet pretraining help. The best model, a 4-block CNN with 406k parameters, reaches **61.9% accuracy and 0.582 macro F1** on the test set. It also runs live on a webcam in `app.py`.

![Demo](assets/demo.gif)

*`app.py` running on a stock video ([source](https://www.pexels.com/video/woman-showing-different-facial-expressions-8066960/)) instead of a webcam, model `cnn_4layers`.*

## Dataset

[FER2013](https://www.kaggle.com/datasets/msambare/fer2013) has 35,887 grayscale face crops (48×48 px) in 7 classes: 28,709 for training and 7,178 for testing. I used 20% of the training images for validation.

- **Imbalanced:** `happy` has 7,215 training images and `disgust` only 436. Accuracy hides how badly a model does on the small classes, so I rank models by **macro F1**, where every class counts equally.
- **Noisy:** the images are low resolution, some labels are wrong, and several classes look alike. Human accuracy is estimated at about 65±5% (Goodfellow et al., 2013). The best published models reach about 73% ([Khaireddin & Chen, 2021](https://arxiv.org/abs/2105.03588)).

## Results

These results are on the held-out test set. The choice of the best model doesn't depend on it, because `cnn_4layers` also has the lowest validation loss and the highest validation accuracy.

| model                 | what changes                                      | accuracy  | macro F1  | params |
|-----------------------|---------------------------------------------------|----------:|----------:|-------:|
| **cnn_4layers**       | 4 conv blocks, BatchNorm, dropout, augmentation*  | **0.619** | **0.582** | 406k   |
| mobilenet_tl          | MobileNetV3Small, ImageNet weights, fine-tuned*   | 0.604     | 0.566     | 943k   |
| mobilenetv3small      | same network, random init*                        | 0.608     | 0.566     | 943k   |
| cnn_3layers_both      | 3 blocks + BatchNorm + augmentation* + class weights | 0.590  | 0.556     | 126k   |
| cnn_3layers_augmented | 3 blocks + BatchNorm + augmentation*              | 0.595     | 0.548     | 126k   |
| cnn_3layers_weights   | 3 blocks + class weights                          | 0.522     | 0.488     | 125k   |
| cnn_3layers           | 3 conv blocks                                     | 0.535     | 0.478     | 125k   |
| baseline_cnn          | 2 conv blocks                                     | 0.493     | 0.456     | 83k    |

\* trained with augmentation and a ReduceLROnPlateau schedule

Per-class F1 for `cnn_4layers`:

| happy | surprise | neutral | angry | sad  | disgust | fear |
|------:|---------:|--------:|------:|-----:|--------:|-----:|
| 0.84  | 0.71     | 0.58    | 0.54  | 0.49 | 0.47    | 0.44 |

[`models/comparison.csv`](models/comparison.csv) has the full numbers: precision, recall, weighted F1, training time, and F1 for every class and model.

![Confusion matrix](assets/figures/cnn_4layers_confusion_matrix.png)

The mistakes follow a pattern:

- A third of the `disgust` images are predicted as `angry`.
- `fear` is mostly confused with `sad`.
- `sad` and `neutral` are mixed up in both directions.

People confuse these pairs too.

### What I learned

- **Augmentation gave the biggest jump.** Without it, every model hit its best validation loss around epoch 7 and then overfitted. With augmentation, the 3-block CNN improved until epoch 66, and macro F1 rose from 0.478 to 0.548. That run also added BatchNorm and an LR schedule, so the gain isn't from augmentation alone.
- **Class weights trade accuracy for the small classes.** They lowered accuracy slightly but raised `disgust` F1 (from 0.33 to 0.41 without augmentation, and from 0.38 to 0.47 with it).
- **A deeper CNN slightly beat MobileNet.** Adding a fourth conv block gave +1.6 macro F1 points with less than half the parameters.
- **ImageNet pretraining didn't help.** The pretrained and the from-scratch MobileNet ended with the same macro F1 (0.566). Upscaled 48×48 grayscale faces are probably too far from ImageNet photos for the features to transfer.
- **Fear and disgust are the hardest classes.** One of them has the lowest F1 in every model. Happy and surprise are the easiest.

## Models

All models take a raw 48×48×1 image. Rescaling happens inside the model.

**CNNs** are built by `build_cnn()` in [`model.py`](model.py). There are no hidden dense layers. The best model uses 4 blocks with 32-64-128-256 filters and dropout 0.2:

```
Rescaling(1/255)
[ Conv2D 3×3 → BatchNorm → ReLU → MaxPool 2×2 ] × 2–4 blocks, 32 → 64 → 128 → 256 filters
Flatten → Dropout → Dense(7, softmax)
```

**MobileNetV3Small** uses the Keras implementation without its top, plus a new head:

```
48×48×1 → Resizing 96×96 → grayscale copied to 3 channels
→ MobileNetV3Small (global average pooling, 576 features) → Dropout(0.3) → Dense(7, softmax)
```

- `mobilenetv3small` starts from random weights. I had to set the BatchNorm momentum to 0.99, because with the Keras default of 0.999 validation collapsed to a single class.
- `mobilenet_tl` starts from ImageNet weights and is trained in two stages. First only the new head trains, with the base frozen. Then the whole network is fine-tuned at lr 1e-4, with the BatchNorm layers kept frozen.

**Training:**

- Adam (lr 1e-3), batch size 128, up to 100 epochs.
- EarlyStopping on validation loss (patience 15, best weights restored).
- Augmentation: random flip, rotation, shift, zoom, brightness and contrast, applied in the `tf.data` pipeline.
- Class weights: sklearn's `balanced` weights raised to the power 0.5, so `disgust` doesn't get a weight of about 9.
- All 8 models together took about 2.5 hours on an RTX 4060 Laptop GPU.

## Live demo (`app.py`)

`app.py` works like this:

1. It reads frames from the webcam (or a video file).
2. It finds the largest face with OpenCV's Haar cascade.
3. It crops the face to 48×48 grayscale and classifies it.
4. The side panel shows the predicted emotion, the probabilities for all 7 classes, and the trained models with their test scores. Number keys switch between models while the app runs.

Under the hood:

- **Smoothing:** predictions are averaged over frames with an exponential moving average, so the label doesn't flicker.
- **Speed:** each model is traced once with `torch.jit.trace` and runs on the CPU. On my laptop this cut inference from ~120 ms to ~10 ms per frame for MobileNet, and to 2–3 ms for the CNNs.

```bash
python app.py                                    # webcam, starts with cnn_4layers
python app.py --model mobilenet_tl --camera 1    # another model / camera
python app.py --video clip.mp4 --record out.mp4  # video file instead of the webcam, save the result
```

Run it from the repository root, because models are loaded from `models/`. Press `q` or `Esc` to quit.

## How to run

The project was built with Python 3.11. From the repository root:

```
python -m venv .venv
.venv\Scripts\activate                 # Windows
source .venv/bin/activate              # Linux / macOS

# GPU only: install the CUDA build of PyTorch first, otherwise pip installs the CPU build
pip install torch --index-url https://download.pytorch.org/whl/cu128

pip install -r requirements.txt
```

The trained models are included, so `app.py` works right away. To reproduce the results:

```bash
python eda.py                                 # downloads FER2013 into data/ (no Kaggle account needed)
python train.py                               # trains all 8 models
python evaluate.py --save-figs assets/figures # test metrics, models/comparison.csv and plots
```

Without `--save-figs`, `evaluate.py` opens 24 plot windows one after another. Keras runs on the PyTorch backend. TensorFlow is only needed for the data pipeline, not for `app.py`.

## Limitations

- FER2013 has label noise, which limits what any model can reach.
- I used only one train/validation split, so differences of about 1 point between models are within noise.
- The Haar cascade finds only roughly frontal faces.
- Webcam images differ from FER2013, so live predictions are less reliable than the test scores. Even, frontal lighting helps.
## Plans
I'm Planning on trying other architectures to achieve better scores.

## License and credits

The code is released under the [MIT License](LICENSE). The following are not covered by it:

- **Dataset:** FER2013, Goodfellow et al., *Challenges in Representation Learning: A report on three machine learning contests* (2013). I used the [Kaggle version](https://www.kaggle.com/datasets/msambare/fer2013), which is listed under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/), with its contents under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/). The dataset is not included in this repository.
- **Trained weights** in `models/`: they were trained on FER2013 and are shared for research and demo use. They are not covered by MIT. Contains information from FER2013, which is made available under the ODbL v1.0.
- **Demo video:** [Anna Tarazevich on Pexels](https://www.pexels.com/video/woman-showing-different-facial-expressions-8066960/), under the Pexels License.
- **Font:** [Barlow](https://github.com/jpt/barlow) by The Barlow Project Authors, under the SIL Open Font License 1.1 ([`assets/fonts/OFL.txt`](assets/fonts/OFL.txt)).
