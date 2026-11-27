# Amazon Reviews Sentiment Analysis using BERT and LSTM

## Project Overview

This project focuses on classifying customer reviews into three sentiment categories: **Negative, Neutral, and Positive** using Deep Learning and Natural Language Processing (NLP).

The project uses the Amazon Reviews Multi dataset and explores two different architectures — a custom LSTM network and a fine-tuned BERT model — to understand and compare their performance on sentiment classification.

## Objectives

- Perform three-class sentiment classification on customer reviews.
- Explore text preprocessing and tokenization using BERT Tokenizer.
- Implement a custom LSTM-based text classification model.
- Fine-tune a pre-trained BERT model for sentiment classification.
- Compare both models using classification metrics.

## Dataset

**Source:** `neonwatty/amazon_reviews_multi` (English configuration)

The dataset contains Amazon customer reviews with features such as:
- `review_title`
- `review_body`
- `review_id`
- `stars`

### Sentiment Mapping

Star ratings are converted into three sentiment classes:

| Star Rating | Sentiment |
|---|---|
| 1–2 stars | Negative |
| 3 stars | Neutral |
| 4–5 stars | Positive |

The notebook uses selected subsets for experimentation:
- Training: 20,000 reviews
- Validation: 3,000 reviews
- Testing: 5,000 reviews

## Technologies Used

- **Language:** Python
- **Deep Learning:** PyTorch
- **NLP:** Hugging Face Transformers
- **Models:** BERT, LSTM
- **Dataset Handling:** Hugging Face Datasets
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Evaluation:** Scikit-learn

## Project Workflow

1. **Dataset Loading:** Load the English Amazon Reviews dataset using Hugging Face Datasets.
2. **Sentiment Labeling:** Convert star ratings into Negative, Neutral, and Positive classes.
3. **Data Preparation:** Select training, validation and testing subsets.
4. **Tokenization:** Use the `bert-base-uncased` tokenizer with padding, truncation and a maximum sequence length of 128.
5. **LSTM Model:** Build a custom neural network using an embedding layer, LSTM layer, dropout and a fully connected output layer.
6. **BERT Fine-Tuning:** Load `bert-base-uncased` with a three-class classification head and fine-tune it using AdamW.
7. **Evaluation:** Compare model predictions using accuracy and classification reports.

## Models Implemented

### 1. LSTM
- Custom LSTM-based text classification architecture.
- Embedding layer with 128-dimensional embeddings.
- LSTM layer with 128 hidden units.
- Dropout regularization.
- Fully connected layer for three-class prediction.
- Trained for 5 epochs.

### 2. BERT
- Pre-trained `bert-base-uncased` model.
- Three-class sequence classification head.
- Fine-tuned using the AdamW optimizer.
- Learning rate: `2e-5`.
- Uses tokenized text and attention masks for classification.

## Model Performance

The following accuracy scores were obtained from the notebook's 5,000-review test set:

| Model | Accuracy |
|---|---:|
| LSTM | 68.78% |
| BERT | 73.42% |

**Observation:** BERT achieved higher overall accuracy than the custom LSTM model in this experiment.

### BERT Classification Report

| Sentiment | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 0.70 | 0.92 | 0.79 |
| Neutral | 0.42 | 0.19 | 0.26 |
| Positive | 0.86 | 0.82 | 0.84 |

The results show that Neutral reviews are more challenging to classify, with a lower recall and F1-score compared to Negative and Positive reviews.

## Key Learning Outcomes

- Understanding transformer-based NLP architectures.
- Implementing a custom LSTM model using PyTorch.
- Fine-tuning pre-trained BERT for sequence classification.
- Working with attention masks, token IDs and padding.
- Comparing deep learning architectures using evaluation metrics.
- Identifying class-wise performance differences and model limitations.

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/toshigoel10/Sentiment-Analysis-NLP.git
   ```

2. Navigate to the project directory:

   ```bash
   cd Sentiment-Analysis-NLP
   ```

3. Install the required libraries:

   ```bash
   pip install torch transformers datasets pandas numpy matplotlib seaborn scikit-learn
   ```

4. Open the notebook in Jupyter or Google Colab:

   ```bash
   jupyter notebook
   ```

5. Run the notebook cells sequentially.

**Note:** GPU acceleration is recommended for model training. The notebook was run using a Tesla T4 GPU.

## Future Improvements

- Improve Neutral sentiment classification.
- Experiment with class balancing techniques.
- Perform hyperparameter tuning.
- Explore additional transformer architectures.
- Conduct detailed error analysis on misclassified reviews.

---

**Project Type:** Deep Learning | Natural Language Processing | Sentiment Classification
