# LLMDA Next-Word RNN

Next-word prediction with LSTM + Attention on the Sherlock Holmes corpus.

## Overview

This project implements a character-level language model using a two-layer LSTM with attention, trained on the public domain text of *The Adventures of Sherlock Holmes* from Project Gutenberg. The model predicts the next character in a sequence and can be used to generate Sherlock Holmes-style text.

## Features

- Downloads and preprocesses the Sherlock Holmes corpus
- Character-level tokenization with a minimal alphabet
- LSTM-based model with Luong-style attention
- Training, evaluation, and text generation scripts
- Reproducible experiments and metrics logging

## Project Structure

```
.
├── artifacts/           # Model checkpoints, metrics, and generated samples
├── data/                # Raw and cleaned corpus files
├── notebooks/           # Jupyter notebooks for walkthroughs and experiments
├── src/                 # Source code (model, training, preprocessing, etc.)
├── poetry.lock
├── pyproject.toml
└── README.md
```

## Setup

1. **Install dependencies**  
   This project uses [Poetry](https://python-poetry.org/) for dependency management.

   ```sh
   poetry install
   ```

2. **Activate the environment**

   ```sh
   poetry shell
   ```

## Usage

### 1. Download the Corpus

```sh
python -m src.download_corpus
```

### 2. Preprocess the Data

```sh
python -m src.preprocess
```

### 3. Train the Model

```sh
python -m src.train --epochs 20 --batch-size 256
```

### 4. Generate Text

```sh
python -m src.generate --seed "It was a cold morning" --words 40 --topk 5
```

### 5. Evaluate the Model

```sh
python -m src.evaluate
```

Or, follow the end-to-end workflow in [notebooks/Assignment_Walkthrough.ipynb](notebooks/Assignment_Walkthrough.ipynb).

## Configuration

- Model and preprocessing parameters can be adjusted in the scripts under `src/`.
- Artifacts (checkpoints, metrics, samples) are saved in the `artifacts/` directory.

## Data

- Raw corpus: `data/sherlock_raw.txt`
- Cleaned corpus: `data/sherlock_clean.txt`

## License

The Sherlock Holmes corpus is from Project Gutenberg and is in the public domain.  
See `data/sherlock_raw.txt` for license details.

---

Author: Aakash Ajay Singh