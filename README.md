# IMDB Sentiment Analysis: TF-IDF vs Word2Vec vs BERT

Classifying IMDB movie reviews as positive or negative, and comparing three ways of turning text into numbers: **TF-IDF**, **Word2Vec** and **BERT embeddings**. All three use the same classifier (Logistic Regression), so the only thing that changes is the text representation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1nCERCZpUT6YmK19AxXz36FrOoJ4ryVle)


## Dataset

[IMDB Large Movie Review Dataset](https://huggingface.co/datasets/imdb), loaded with Hugging Face `datasets`:

* 25,000 training reviews and 25,000 test reviews
* Perfectly balanced: 50% positive, 50% negative
* Reviews average about 230 words, and some are much longer
