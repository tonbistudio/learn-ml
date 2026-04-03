# Episode 1: PyTorch

Train a neural network to predict Pokemon card prices from card attributes.

## Setup

Run `fetch_data.py` first to download the dataset from the Pokemon TCG API.

## Scripts (run in order)

1. `fetch_data.py` -- Fetch ~2,000 real Pokemon cards with market prices
2. `step1_tensors.py` -- Convert data to tensors, explore shape/dtype/device
3. `step2_model.py` -- Build the neural network (nn.Module)
4. `step3_training_step.py` -- Walk through one training step manually
5. `step4_train.py` -- Full training loop (100 epochs)
6. `step5_evaluate.py` -- Evaluate on test set, generate plots
