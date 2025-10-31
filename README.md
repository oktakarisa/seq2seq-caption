# Seq2Seq Assignment

Sequence-to-sequence models for machine translation and image captioning.

## Project Structure

```
seq2seq-caption/
├── data/
│   ├── fra.txt              # English-French translation dataset
│   ├── vocab.pkl            # Image captioning vocabulary
│   └── test_images/         # Test images for captioning
│       └── test_shapes.jpg
├── models/                  # Pre-trained model weights (excluded from git)
│   ├── encoder-5-3000.pkl
│   └── decoder-5-3000.pkl
├── plots/                   # Generated plots
├── seq2seq-caption.ipynb    # Main notebook with all problems
├── seq2seq-caption.py       # Executable Python script
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Setup

1. Create virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Linux/Mac
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Notebook
```bash
jupyter notebook seq2seq-caption.ipynb
```

### Python Script
```bash
python seq2seq-caption.py
```

## Assignment Problems

 ### Issue 1: English-French machine translation using a character-level LSTM sequence-to-sequence model.
 - Preprocessing and data loading - Model construction and training (3 epochs, 3000 samples)
 Testing and inference

**Training Results:**

![Problem 1 Training History](plots/problem1_training_history.png)

### Problem 2: Captioning Images
 PyTorch models that have already been trained to produce captions for pictures.
 Pre-trained encoder and decoder weights should be loaded.
 - Handle test pictures
 Create and present captions

**Caption Generation Results:**

![Problem 2 Image Caption](plots/problem2_test_shapes.jpg_caption.png)

### Problem 3: Converting the PyTorch image captioning model to Keras for implementation.
 Keras model architecture

 Strategies for converting weight

 ### Problem 4: Advanced Code Rewriting
 PyTorch model.py is rewritten in Keras utilizing the seq2seq pattern.

 ### Problem 5: Advanced Research Survey
 Translation from Japanese to English using the implementation of Problem 1
 Advanced techniques for machine translation
 Techniques for generating images from text

## Required Files

Download and place these files before running:

1. **Problem 1**: `data/fra.txt` - English-French dataset
   - Source: http://www.manythings.org/anki/fra-eng.zip

2. **Problem 2**: Pre-trained model weights
   - `models/encoder-5-3000.pkl`
   - `models/decoder-5-3000.pkl`
   - `data/vocab.pkl`
   - Source: https://github.com/yunjey/pytorch-tutorial (image captioning tutorial)

## Outcomes

 The `plots/` directory contains assessment plots:
 - `problem1_training_history.png`  Machine translation training and validation curves
 - `problem2_test_shapes.jpg_caption.png`  A demonstration of image captioning

 ## Remarks

 Training is set up for a brief demo (three epochs); large files (models, datasets) are excluded using.gitignore; assessment plots are tracked in git for rendering on GitHub;
 The notebook has all of the code arranged with little comments.
