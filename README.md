# IMDB Sentiment Analysis: TF-IDF vs Word2Vec vs BERT

Classifying IMDB movie reviews as positive or negative, and comparing three ways of turning text into numbers: **TF-IDF**, **Word2Vec** and **BERT embeddings**. All three use the same classifier (Logistic Regression), so the only thing that changes is the text representation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nCERCZpUT6YmK19AxXz36FrOoJ4ryVle)

## Results

| Model | Accuracy | Precision | Recall | F1 | Feature time | Train time |
|---|---|---|---|---|---|---|
| TF-IDF | **89.5%** | 0.892 | 0.898 | **0.895** | 56 s | 1.3 s |
| Word2Vec | 83.8% | 0.838 | 0.836 | 0.837 | 65 s | 1.1 s |
| BERT | 85.9% | 0.860 | 0.857 | 0.858 | 12.3 min | 8.0 s |

Evaluated on the 25,000-review IMDB test set. Run on Google Colab with a T4 GPU.

## Dataset

[IMDB Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb), loaded with Hugging Face `datasets`:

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

* **TF-IDF worked best** (89.5% accuracy). Sentiment depends a lot on strong words, and its top weights show exactly that: "great", "excellent", "perfect" vs "worst", "awful", "waste". Bigrams like "the best" and "the worst" also ranked high.
* **BERT came second** (85.9%). It was used frozen with only the [CLS] vector, which isn't trained for sentiment, and reviews were cut at 256 tokens.
* **Word2Vec came last** (83.8%). Averaging word vectors loses word order, and Word2Vec even puts "good" and "bad" close together (similarity 0.75) because they appear in the same contexts.
* **Time and resources:** TF-IDF and Word2Vec took about a minute each on CPU. BERT needed a GPU and about 12 minutes, roughly 13x slower.
* **Errors are shared:** 77% of TF-IDF's mistakes were also wrong for Word2Vec, so most errors come from genuinely hard reviews. Review length made no difference (231 vs 228 words).
* **Common error types:** sarcasm, positive reviews that describe a sad or dark plot, and mixed reviews.
* **Next step:** fine-tuning BERT would likely beat all three, but needs much more GPU time.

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
