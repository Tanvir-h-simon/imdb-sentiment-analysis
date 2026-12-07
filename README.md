# IMDB Sentiment Analysis: TF-IDF vs Word2Vec vs BERT

Classifying IMDB movie reviews as positive or negative, and comparing three ways of turning text into numbers: **TF-IDF**, **Word2Vec** and **BERT embeddings**. All three use the same classifier (Logistic Regression), so the only thing that changes is the text representation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Tanvir-h-simon/imdb-sentiment-analysis/blob/main/notebooks/imdb_sentiment.ipynb)

## Results

| Model | Accuracy | Precision | Recall | F1 | Feature time | Train time |
|---|---|---|---|---|---|---|
| TF-IDF | [ ] | [ ] | [ ] | [ ] | [ ] s | [ ] s |
| Word2Vec | [ ] | [ ] | [ ] | [ ] | [ ] s | [ ] s |
| BERT | [ ] | [ ] | [ ] | [ ] | [ ] min | [ ] s |

Evaluated on the 25,000-review IMDB test set. Run on Google Colab with a T4 GPU.

## Dataset

[IMDB Large Movie Review Dataset](https://huggingface.co/datasets/imdb), loaded with Hugging Face `datasets`:

* 25,000 training reviews and 25,000 test reviews
* Perfectly balanced: 50% positive, 50% negative
* Reviews average about 230 words, and some are much longer

## Approach

### Preprocessing

* Lowercase, remove HTML tags (`<br />`), remove punctuation and extra spaces
* Stopwords are **kept**, because words like "not" and "no" change the sentiment
* For BERT, only HTML tags are removed. BERT has its own tokenizer and uses punctuation

### 1. TF-IDF + Logistic Regression

`TfidfVectorizer` with 50,000 features and unigrams + bigrams, so phrases like "not good" become their own feature.

### 2. Word2Vec + Logistic Regression

A Word2Vec model (100 dimensions) trained on the training reviews. Each review is represented by the **average** of its word vectors.

### 3. BERT embeddings + Logistic Regression

Pre-trained `bert-base-uncased`, used frozen (no fine-tuning). Each review is truncated to 256 tokens, and the **[CLS]** token vector (768 numbers) is used as the review embedding.

## Analysis

* **Best approach:** [ ]
* **TF-IDF:** sentiment depends heavily on specific words ("worst", "excellent", "waste") and short phrases, which TF-IDF with bigrams captures directly.
* **Word2Vec:** averaging word vectors loses word order and mixes positive and negative words, so some information is lost.
* **BERT:** understands context, but here it was frozen, used only the [CLS] vector, and cut reviews at 256 tokens.
* **Time and resources:** TF-IDF and Word2Vec run in seconds on a CPU. BERT needed a GPU and took [ ] minutes for feature extraction.
* **Common errors:** mixed reviews (praise and criticism together), sarcasm, and long reviews that describe the plot before giving an opinion.
* **Next step:** fine-tuning BERT on IMDB would likely beat all three, but it needs much more GPU time.

## Project structure

```
imdb-sentiment-analysis/
├── notebooks/
│   └── imdb_sentiment.ipynb   # full project: data, 3 approaches, results, error analysis
├── requirements.txt
└── README.md
```

## How to run

The easiest way is the **Open in Colab** button above. Set **Runtime → Change runtime type → T4 GPU**, then run all cells.

To run locally:

```bash
git clone https://github.com/Tanvir-h-simon/imdb-sentiment-analysis.git
cd imdb-sentiment-analysis
pip install -r requirements.txt
jupyter notebook notebooks/imdb_sentiment.ipynb
```

For BERT, a GPU is strongly recommended. On CPU, set `N_SAMPLES = 5000` in the BERT section.
