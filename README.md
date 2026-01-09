# Week 8 — Day 2: Augmentation Strategies

## Goal
Learn practical image augmentation techniques and the tradeoffs they introduce:
- label-preserving vs label-mixing
- invariances (translation, small occlusions)
- when augmentation helps vs hurts

You’ll implement augmentations in pure NumPy and measure their effect on validation accuracy.

## Outcome
By the end you will be able to:
- Implement common augmentations (shift, noise, cutout)
- Implement label-mixing augmentations (mixup, cutmix-style)
- Explain why augmentation reduces overfitting and improves robustness
- Debug augmentation pipelines (shape, dtype, leakage, label correctness)

## How to Start
Open:
- `aug_student_lab.ipynb`

Run cells top-to-bottom.

## Lab Rules
- No hardcoding outputs.
- Deterministic seeds.
- Keep shapes explicit and assert them.

## Out of Scope
- AutoAugment / RandAugment policy search
- GPU pipelines / high-performance image transforms

## Notebook Rules
- Must run top-to-bottom.
- Do not rename notebooks.

## Dataset + Why
We use `sklearn.datasets.load_digits`:
- built-in (no downloads)
- 8×8 grayscale images
- fast enough to run multiple training runs

---

## Sections / Tasks (Student Notebook)

### Section 0 — Baseline
- Train a small NumPy MLP on digits without augmentation.

### Section 1 — Implement augmentations
Implement per-image transforms:
- random translate (shift)
- additive Gaussian noise
- cutout (random square mask)

### Section 2 — Label-mixing augmentations
Implement batch transforms:
- mixup (images and soft labels)
- cutmix-style (patch swap + mixed labels)

### Section 3 — Compare runs
Compare validation accuracy across:
- no augmentation
- shift/noise/cutout
- mixup
- cutmix-style

---

## Checkpoint Questions
1. Which augmentations are label-preserving and which mix labels?
2. Why does mixup require a loss that supports soft labels?
3. When can augmentation hurt validation accuracy?
4. What is “train-time only” augmentation and why must it not be applied to validation?

## Interview Angles / Gotchas
- Augment only the training data; validation/test must reflect the true distribution.
- Mixing labels requires a loss that supports soft targets.
- Beware augmentations that break label semantics (too aggressive transforms).

## Submission Expectations
- Completed notebook
- Short answers to checkpoint questions

## Stretch Problems
- Add random rotation (90-degree for 8×8) and evaluate.
- Try stronger cutout and see under/over-regularization.
- Try mixup alpha values (0.1, 0.4, 1.0) and compare.
