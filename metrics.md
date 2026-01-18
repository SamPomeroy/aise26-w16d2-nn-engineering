## Training Notes

Earlier in the week, I struggled to connect the concepts behind neural
network training. After spending time working with pretrained models,
switching mental gears to building and training a model from scratch felt
harder than expected, and on Tuesday the pieces were not clicking.

By Thursday, implementing a small, contained example helped things finally
settle. I still do not fully comprehend all of the terminology or theory,
but the mechanics of the training loop and data flow stopped feeling
mysterious. That shift—from confusion to orientation—was a relief.

This project trains a simple MLP on FashionMNIST with a custom LearnedAffine
layer that applies a learnable scale and bias to intermediate features.
Training ran for three epochs using AdamW and a StepLR scheduler, reaching
an accuracy of approximately 87% by the final epoch:

- Epoch 1 accuracy: 84.2%
- Epoch 3 accuracy: 87.1%

The model trained stably, and separating train and evaluation phases using
`train()`, `eval()`, and `no_grad()` reinforced patterns that previously
felt abstract.

If extending this work, I would focus on better understanding optimizer and
scheduler behavior rather than changing model complexity. Even without full
theoretical clarity yet, it was encouraging to reach a point where the code
made sense and no longer felt opaque.
