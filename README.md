# Flow matching from scratch

A 7.4M-parameter transformer that turns noise into Fashion-MNIST images by category, written in PyTorch. Three experiments measure sampling steps, guidance strength and LoRA fine-tuning.

![Generated samples](results/samples.png)

*Generated images at guidance `w=2`. Columns: T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, ankle boot.*

The base model trains on nine classes, with bags held out for the LoRA experiment. A separate classifier (94.0% test accuracy) recognises 99% of its images at `w=2` and 50 steps.

## Experiments

FID here uses the features of that classifier, so the values compare settings in this project only. Lower is better. Real test images score about 1. Each setting generates 2,700 images from the same starting noise.

### Sampling steps

![Sampling steps](results/steps.png)

*Rows: 1, 4, 10 and 50 steps.*

| Steps (`w=1`) | FID | Accuracy | ms per image (T4) |
|---|---|---|---|
| 1 | 781.3 | 69.8% | 0.4 |
| 4 | 75.7 | 93.1% | 1.5 |
| 10 | 31.2 | 91.4% | 3.8 |
| 50 | 19.3 | 89.8% | 19.2 |

One step gives a blurry average of each class, and most of the quality arrives by step 10. Going from 10 to 50 steps lowers FID further, from 31 to 19, at five times the cost.

### Guidance strength

![Guidance strength](results/guidance.png)

*Rows: `w` = 1, 2, 4 and 7.*

| `w` (50 steps) | FID | Accuracy | Diversity |
|---|---|---|---|
| 1 | 19.3 | 89.8% | 24.5 |
| 2 | 34.2 | 98.9% | 21.9 |
| 4 | 120.6 | 99.9% | 20.1 |
| 7 | 197.1 | 100.0% | 19.3 |

Stronger guidance makes images easier to classify but less varied and less like real ones. `w=2` gains nine points of accuracy for a modest rise in FID, and higher values add almost no accuracy.

### LoRA: teaching the model bags

![LoRA](results/lora.png)

*Rows: base, LoRA rank 2, 4 and 8, embedding only, full fine-tuning. Left half: bags. Right half: the nine original classes.*

| Method | Trainable weights | Bag FID | Bag accuracy | Accuracy on the other nine |
|---|---|---|---|---|
| Base | 0 | 1909.6 | 0.7% | 89.8% |
| LoRA, rank 2 | 70,912 | 85.8 | 98.2% | 13.3% |
| LoRA, rank 4 | 141,568 | 58.3 | 98.9% | 10.4% |
| LoRA, rank 8 | 282,880 | 45.7 | 98.6% | 9.9% |
| Embedding only | 256 | 1209.9 | 34.1% | 89.8% |
| Full fine-tuning | 7,419,652 | 32.0 | 99.2% | 2.5% |

Rank 8 learns convincing bags with 3.8% of the weights that full fine-tuning updates. A single new embedding is not enough: it leaves the other classes untouched but reaches only 34% bag accuracy.

## What failed

Fine-tuning on bags alone made the model forget everything else. With the rank 8 adapter on, accuracy on the original nine classes drops from 90% to 10%, because most of their images turn into bags. The training data held no other class, so nothing kept their outputs in place. Removing the adapter restores the base model exactly, which full fine-tuning cannot do. Mixing some images of the original classes into fine-tuning is the obvious next test.

## Limitations

- The model works on 28×28 greyscale pixels and category labels, not on compressed images and text.
- FID depends on a small classifier trained here and cannot be compared with published values.
- Every setting was measured with one random seed.
- Learning rates differ between the fine-tuning methods and were not tuned.

## How it works

- **Flow matching** (`src/flow.py`): mix noise and an image at a random time `t`, predict `image - noise`, then sample with Euler steps.
- **Transformer** (`src/model.py`): 2×2 patches, 196 tokens, width 256, 6 blocks, 4 heads, with time and class conditioning through adaLN-Zero.
- **LoRA** (`src/lora.py`): low-rank updates on the attention, MLP and adaLN layers, plus a new bag embedding.
- **Metrics** (`src/metrics.py`): FID, category accuracy and diversity.

## Run it

[`results.ipynb`](results.ipynb) holds the complete run that produced these results, on a Colab T4. Base training took about 60 seconds per epoch for 50 epochs. The same steps are available as scripts:

```bash
pip install -r requirements.txt
python -m pytest
python -m src.classifier --epochs 10
python train.py
python experiments.py steps
python experiments.py guidance
for m in lora2 lora4 lora8 embedding full; do python finetune.py --method $m; done
python experiments.py lora
```
