# Episode 2: Transformers

Build a mini-GPT from scratch and train it to generate text.

## Setup

Place your training text in `input.txt` in this directory. Any plain text works -- books, articles, wiki pages. Aim for 500KB-3MB.

## Scripts (run in order)

1. `step1_attention.py` -- Implement single-head attention, visualize attention weights
2. `step2_multihead_mask.py` -- Multi-head attention with causal masking
3. `step3_transformer_block.py` -- Assemble the full mini-GPT architecture
4. `step4_train.py` -- Train on your text (~5-15 min on GPU)
5. `step5_generate.py` -- Generate text with different prompts and temperatures
