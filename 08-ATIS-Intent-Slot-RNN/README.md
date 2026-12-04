# RNN Models for Spoken Language Understanding with PyTorch

This project studies Spoken Language Understanding (SLU) on the ATIS dataset. It addresses two closely related dialogue-system tasks: intent detection, which identifies the user's main goal, and slot filling, which assigns a semantic label to each token in the utterance.

Three recurrent approaches are implemented and compared: separate bidirectional RNN models for intent and slot prediction, a jointly trained bidirectional LSTM with two output heads, and a joint encoder–decoder model that generates slot labels as a sequence. The project includes the original exploratory notebook and a modular Python implementation with configuration-driven training and evaluation.

The work is inspired by *Attention-Based Recurrent Neural Network Models for Joint Intent Detection and Slot Filling* by Bing Liu and Ian Lane. The ATIS dataset is available from the [ATIS Dataset on Kaggle](https://www.kaggle.com/datasets/siddhadev/atis-dataset-clean).

## Highlights

- Intent detection across 17 ATIS intent categories.
- Token-level slot filling using BIO-style semantic labels.
- Whitespace tokenization and training-set vocabulary construction.
- Dynamic batch padding with a custom PyTorch collate function.
- Separate bidirectional RNN models for intent and slot prediction.
- A joint bidirectional LSTM with intent and slot heads.
- A joint encoder–decoder model with greedy slot decoding.
- Cross-entropy training with the Adam optimizer.
- Evaluation with intent accuracy and `seqeval` slot F1-score.
- YAML-based experiment configuration.

## Project Structure

```text
.
├── configs/
│   └── config.yaml                    # Experiment configuration
│
├── data/                              # ATIS CSV files (ignored by Git)
│   ├── atis.train.csv
│   ├── atis.dev.csv
│   └── atis.test.csv
│
├── figs/                              # Tracked experiment visualizations for README
│
├── models/                            # Checkpoints (ignored by Git)
├── notebooks/
│   └── ATIS-Intent-Slot-RNN.ipynb     # Exploratory implementation
├── reports/                           # Generated reports (ignored by Git)
│
├── scripts/
│   ├── __init__.py
│   ├── evaluate.py                    # Evaluation entry point
│   └── train.py                       # Training entry point
│
├── src/
│   ├── __init__.py
│   ├── config.py                       # YAML configuration loading
│   ├── data.py                         # Dataset and dataloaders
│   ├── evaluation.py                   # Test-set evaluation
│   ├── models.py                       # RNN, LSTM, and encoder–decoder models
│   ├── training.py                     # Training loops and checkpoint saving
│   └── utils.py                        # Seeds, devices, and utility functions
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Dataset and Data Preparation

The ATIS dataset contains utterances about air travel. Each record contains a token sequence, a matching sequence of slot labels, and one intent label. The stored split contains:

| Split | Samples |
|---|---:|
| Training | 4,274 |
| Validation | 572 |
| Test | 586 |

Sentences and slot sequences are tokenized with whitespace splitting. The training set builds a word vocabulary containing `<PAD>` and `<UNK>`:

- `<PAD>` is used to make sequences in the same batch have equal length.
- `<UNK>` represents words that are not present in the training vocabulary.

Slot labels follow the BIO convention. `B-` marks the beginning of an entity, `I-` marks a continuation, and `O` marks a token outside an entity. Padding labels use `-100` so they are excluded from the slot loss.

Each batch is padded only to its own longest sequence through a custom `collate_fn`. This reduces unnecessary computation compared with padding every batch to the longest sentence in the complete dataset.

## Model Architectures

### Separate BiRNN Models

The basic approach uses two independent bidirectional RNN models:

- The intent model embeds the input tokens, processes them with a bidirectional RNN, concatenates the final forward and backward hidden states, and predicts one intent.
- The slot model embeds the input tokens, processes them with a bidirectional RNN, and predicts one slot label for every token.

Both models use an embedding dimension of 128, hidden dimension of 128, dropout of 0.5, and linear output layers.

![Intent BiRNN training curves](figs/birnn_intent_training_curves.png)

![Slot BiRNN training curves](figs/birnn_slot_training_curves.png)

### Joint BiLSTM

The joint model uses one bidirectional LSTM encoder followed by two task-specific heads:

- A slot head predicts a label for each token representation.
- An intent head uses a masked pooled sentence representation to predict the utterance intent.

The joint loss is the sum of the slot cross-entropy loss and intent cross-entropy loss.

![Joint BiLSTM training curves](figs/joint_bilstm_training_curves.png)

### Joint Encoder–Decoder

The encoder–decoder model encodes the input utterance with a bidirectional LSTM and uses a recurrent decoder to generate the slot-label sequence. The decoder begins with `<BOS>` and generates labels step by step using greedy decoding. `<EOS>` is used as a special sequence boundary token when adapting slot labels for sequence generation. The encoder representation also feeds an intent classification head.

Because the decoder predicts each slot label autoregressively, an early mistake can affect later predictions. This makes the model useful for studying non-aligned sequence generation, while also making slot prediction more difficult than direct token-level classification.

![Encoder–decoder training curves](figs/encoder_decoder_training_curves.png)

## Training Configuration

| Configuration | Value |
|---|---:|
| Framework | PyTorch |
| Embedding dimension | 128 |
| RNN/LSTM hidden dimension | 128 |
| Encoder–decoder decoder embedding | 64 |
| Encoder–decoder decoder hidden dimension | 256 |
| Batch size | 32 |
| Epochs | 10 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Cross Entropy |
| Random seed | 0 |
| Device | CUDA when available, otherwise CPU |

The best checkpoint is selected using validation loss. The modular trainer saves the model state, optimizer state, vocabulary, label classes, metrics, and configuration into the `models/` directory.

## Evaluation

Intent detection is evaluated with classification accuracy. Slot filling is evaluated with `seqeval`, which measures entity-level sequence performance rather than treating every slot token as an unrelated independent class.

The stored notebook outputs report the following test results:

| Model | Intent accuracy | Slot F1-score |
|---|---:|---:|
| Separate BiRNN models | 92.32% | 93.45% |
| Joint BiLSTM | **97.95%** | **94.61%** |
| Joint encoder–decoder | 96.76% | 61.42% |

The joint BiLSTM provides the strongest combined result in the stored experiment. The encoder–decoder obtains strong intent accuracy but weaker slot F1 because greedy autoregressive decoding can propagate early slot-label errors through the rest of the generated sequence.

## Modular Implementation

The modular implementation separates the workflow into reusable components:

- `config.py` loads and resolves paths from `configs/config.yaml`.
- `data.py` reads ATIS CSV files, builds vocabularies, encodes labels, and creates dataloaders.
- `models.py` contains the separate BiRNN, joint BiLSTM, and encoder–decoder architectures.
- `training.py` contains training and validation loops and checkpoint serialization.
- `evaluation.py` computes intent accuracy and slot F1-score.
- `utils.py` provides reproducibility, device selection, and general utilities.

The `scripts/` directory provides command-line entry points for training and evaluation.

## Installation and Usage

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run modular training from the project root:

```bash
python -m scripts.train --config configs/config.yaml
```

Evaluate the best saved checkpoint:

```bash
python -m scripts.evaluate --config configs/config.yaml --checkpoint models/best_joint_bilstm.pt
```

The notebook contains the exploratory data inspection, model definitions, training experiments, evaluation reports, and stored training figures.

## Notes

- Dataset files, checkpoints, reports, Python caches, and local experiment artifacts are excluded from Git through `.gitignore`.
- Source code, notebooks, configuration files, requirements, and the `figs/` directory are kept as repository artifacts.

---

**Part of my Neural Networks & Deep Learning coursework.**
