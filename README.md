# GPT From Scratch

A GPT-style character-level language model built from scratch using Python and PyTorch, inspired by Andrej Karpathy's Let's Build GPT tutorial.

## Project Overview

This project explores the internal architecture of Generative Pre-trained Transformers (GPT) by implementing the major components of a Transformer-based language model.

The model is trained on the Tiny Shakespeare dataset to generate Shakespeare-style text.

## Features

- Character-level tokenization
- Bigram language model
- Self-attention mechanism
- Query, Key and Value architecture
- Multi-head attention
- Feed Forward Neural Network
- Transformer blocks
- Token and positional embeddings
- GPT-style language model
- Model training and text generation
- Training and validation loss evaluation

## Technologies Used

- Python
- PyTorch
- NumPy
- Git and GitHub

## Dataset

Tiny Shakespeare dataset by Andrej Karpathy.

## Installation

Clone the repository:

```bash
git clone git clone https://github.com/Anitej07/GPT-From-Scratch.git
cd GPT-From-Scratch
```

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python gpt.py
```

## Learning Outcomes

This project helped explore neural networks, attention mechanisms, Transformer architecture, language modelling, model optimization and text generation.

## Credits

Inspired by Andrej Karpathy's Let's Build GPT tutorial.
## Model Evaluation

The GPT model was trained on the Tiny Shakespeare dataset and evaluated using training loss, validation loss and perplexity.

### Results

| Evaluation Metric | Training | Validation |
|---|---:|---:|
| Cross Entropy Loss | 1.7216 | 1.8665 |
| Perplexity | 5.5934 | 6.4655 |

### Understanding the Results

- **Training Loss:** Measures how well the model predicts characters in the training dataset.
- **Validation Loss:** Measures how well the model performs on unseen data.
- **Perplexity:** Measures the model's uncertainty when predicting the next character. Lower values generally indicate better predictions.

The results indicate that the model learned character-level patterns from the Shakespeare dataset and generated Shakespeare-style text.

*Note: Results are from one training run and may vary between runs.*
