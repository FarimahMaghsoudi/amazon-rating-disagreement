"""Feature definitions for Phase 3 predictive models."""

TARGET = "rating"
GROUP = "parent_asin"

TEXT_FEATURES = [
    "title",
    "text_prepared",
]

NUMERIC_FEATURES = [
    "review_year",
    "review_month",
    "product_price",
    "product_features_count",
    "product_description_word_count",
    "product_title_word_count",
]

BINARY_FEATURES = [
    "verified_purchase_flag",
    "price_missing",
    "product_features_missing",
    "product_description_missing",
    "metadata_found",
]

STRUCTURED_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES

def build_structured_preprocessor():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )),
        ("scaler", StandardScaler()),
    ])

    binary_pipeline = SimpleImputer(
        strategy="most_frequent",
        keep_empty_features=True,
    )

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("binary", binary_pipeline, BINARY_FEATURES),
    ])

def add_review_text(data):
    data = data.copy()

    data["review_text"] = (
        data["title"].fillna("")
        + " "
        + data["text_prepared"].fillna("")
    ).str.strip()

    return data


def build_text_preprocessor():
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=6000,
        min_df=5,
        max_df=0.95,
        sublinear_tf=True,
        norm="l2",
        stop_words=None,
    )