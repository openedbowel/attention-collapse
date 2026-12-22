# Do Attention Heads Collapse?

Code for a paper written for IF2123 Linear Algebra and Geometry, Institut Teknologi Bandung.

An attention head collapses when all rows of its attention matrix are almost the same, so the matrix is close to rank 1. This program checks how often that happens in GPT-2. It counts how many singular values are needed to keep 90% of the energy of each attention matrix.

## Files

- `svd_attention.py`: runs GPT-2 and does the calculation
- `figures.py`: draws the figures and prints the error table
- `paragraphs.txt`: the 20 paragraphs used as input
- `results.json`: the results used in the paper

## How to run

    pip install -r requirements.txt
    python svd_attention.py
    python figures.py

GPT-2 (about 550 MB) is downloaded the first time. After that it takes less than a minute on a laptop.

## Data

The paragraphs come from the test part of [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext), which is based on Wikipedia and shared under CC BY-SA. The model is [GPT-2](https://huggingface.co/gpt2).
