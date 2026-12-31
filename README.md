# Movie Genre Classification — CodSoft Internship (Task 1)

This project was developed as **Task 1** of the **CodSoft Machine Learning Internship**. It predicts a movie's genre from its title and plot summary using TF-IDF feature extraction (word 1–2 grams) and classical linear/probabilistic classifiers in scikit-learn.

## Project Overview

- **Internship:** CodSoft — Machine Learning Internship
- **Task:** Task 1 — Movie Genre Classification
- **Approach:** TF-IDF (unigrams + bigrams, up to 100k features) with `MultinomialNB`, `LogisticRegression`, and `LinearSVC`
- **Best Model:** `LogisticRegression(C=5.0)` — **61.49% test accuracy** across 27 genres

## Dataset

Source: IMDb movie plot summaries (`Genre Classification Dataset/`, `:::` separated text files):

| File | Rows | Fields |
|---|---|---|
| `train_data.txt` | 54,214 | `id`, `title`, `genre`, `description` |
| `test_data.txt` | 54,200 | `id`, `title`, `description` |
| `test_data_solution.txt` | 54,200 | `id`, `title`, `genre`, `description` |

> **Note:** The raw dataset `.txt` files (~105 MB total) and the serialized model (`model/movie_genre_model.joblib`, ~25 MB) are excluded from Git via `.gitignore`. Place the dataset files inside `Genre Classification Dataset/` before running training.

### Key Dataset Characteristics

- **27 single-label genres** with heavy class imbalance.
- After dropping 128 exact duplicate plot summaries in training (to avoid conflicting labels), **54,086 training rows** remain.
- Top genres (post-deduplication): `drama` (13,572 / 25.09%), `documentary` (13,079 / 24.18%), `comedy` (7,429 / 13.74%), `short` (5,061 / 9.36%).
- Smallest genres: `war` (132 / 0.24%), `news` (181 / 0.33%), `game-show` (194 / 0.36%), `history` (243 / 0.45%), `biography` (265 / 0.49%).
- Missing `title` / `description` values are safely filled with empty strings during loading.

## Methodology

1. **Text Preprocessing (`clean_text` & `build_text`):** Combines `title` + `description`, lowercases text, and collapses newlines, tabs, and extra whitespace.
2. **Feature Engineering (`make_vectorizer`):**
   - `TfidfVectorizer` with word `(1, 2)` n-grams
   - `min_df=2`, `max_df=0.9`, `max_features=100_000`
   - `stop_words="english"`, `strip_accents="unicode"`, `sublinear_tf=True`
3. **Train/Validation Split:** 80/20 stratified split (43,268 train / 10,818 validation, `random_state=42`).
4. **Model Selection & Final Fit:** Compares three classifiers on validation accuracy; refits the winning model on all 54,086 training rows with a fresh vectorizer; saves the full scikit-learn `Pipeline` with `joblib`; evaluates on the test set against `test_data_solution.txt`.

## Results

### Validation Set Comparison (80/20 Split)

| Model | Accuracy | Macro F1 | Weighted F1 | Fit Time |
|---|---:|---:|---:|---:|
| **LogisticRegression (`C=5.0`)** | **0.6071** | **0.3466** | **0.5752** | 173.9 s |
| LinearSVC (`C=0.5`) | 0.6049 | 0.3462 | 0.5707 | 6.5 s |
| MultinomialNB (`alpha=0.1`) | 0.5422 | 0.1738 | 0.4671 | 0.3 s |

### Test Set Performance (Best Model: LogisticRegression)

| Metric | Score |
|---|---:|
| **Accuracy** | **0.6149** |
| **Macro F1** | **0.3574** |
| **Weighted F1** | **0.5844** |

- **Strongest genres (F1):** `western` (0.8542), `documentary` (0.7728), `game-show` (0.6959), `horror` (0.6602), `drama` (0.6588), `comedy` (0.5956), `music` (0.5949).
- **Challenging rare genres (F1):** `biography` (0.0000), `history` (0.0081), `mystery` (0.0525), `musical` (0.0831), `crime` (0.1077), `romance` (0.1081).

### Confusion Matrix

![Normalized Confusion Matrix](outputs/confusion_matrix.png)

## Repository Structure

```text
CODSOFT_TASK1/
├── movie_genre_classifier.py        # CLI for training, evaluation, and prediction
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Ignores cache, raw dataset txt, and model binary
├── Genre Classification Dataset/
│   └── description.txt              # Dataset format & source info
└── outputs/
    ├── class_distribution.csv       # Genre counts and shares (train set)
    ├── confusion_matrix.png         # Normalized test confusion matrix
    ├── metrics.json                 # Summary validation & test metrics
    ├── model_comparison.csv         # Validation comparison across models
    ├── test_predictions.csv         # Predicted genres for all 54,200 test movies
    ├── test_report.txt              # Per-class test classification report
    └── validation_report.txt        # Per-class validation classification report
```

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Requires Python 3.10+. Tested with Python 3.14 and scikit-learn 1.8.0.

### 2. Train, Evaluate & Predict Test Set

Place `train_data.txt`, `test_data.txt`, and `test_data_solution.txt` inside `Genre Classification Dataset/`, then run:

```bash
python movie_genre_classifier.py train
```

This trains all candidate models, selects the best one, saves the pipeline to `model/movie_genre_model.joblib`, and writes all evaluation artifacts to `outputs/`.

### 3. Predict Genre for a New Plot Summary

```bash
# From inline text
python movie_genre_classifier.py predict --text "A young detective investigates a series of murders."

# From a file
python movie_genre_classifier.py predict --file plot.txt

# Show top 5 predictions
python movie_genre_classifier.py predict --text "A crew journeys through a wormhole." --top-k 5
```

## Observations & Possible Improvements

1. **Strip whitespace around `:::` delimiter:** `pd.read_csv(..., sep=":::")` leaves leading/trailing spaces in `genre` values (e.g., `" drama "`). Calling `.str.strip()` on string columns after loading will produce cleaner reports and CSVs.
2. **Handle class imbalance:** Using `class_weight="balanced"`, threshold tuning, or probability calibration can improve recall and F1 on underrepresented genres (`biography`, `history`, `mystery`, `musical`).
3. **Speed vs. accuracy trade-off:** `LinearSVC` achieved nearly identical accuracy (`0.6049` vs. `0.6071`) and macro F1 (`0.3462` vs. `0.3466`) in **6.5 s** compared to **173.9 s** for `LogisticRegression` (~27× faster).
4. **Richer text representations:** Combining word n-grams with character n-grams (via `FeatureUnion`) or fine-tuning a transformer model (e.g., DistilBERT) can capture semantic cues that bag-of-words misses.
5. **Cross-split deduplication check:** Deduplicating exact summaries and checking for train/test overlap before splitting ensures stricter leakage-free evaluation.

## License

Created for educational purposes as part of the CodSoft Machine Learning Internship.
