"""The tools of the task agents. Each one is a thin wrapper around a function in urlagents/steps.

The docstrings are sent to the LLM: they tell it what a tool does and which parameters exist.
`run(step, function, **parameters)` executes the function, logs the call and returns its facts as JSON.
"""
from smolagents import tool

from .steps import evaluation, execution, features, filtering, outliers, transformation


def build_tools(run) -> dict[str, list]:
    # ---- Agent 1 ---------------------------------------------------------
    @tool
    def load_csv(sample_percent: float | None = None) -> str:
        """Reads the raw URL file into the workspace.

        Args:
            sample_percent: Share of the records to use, from 1 to 100. Leave out for the default.
        """
        return run("data_transformation", transformation.load_csv, sample_percent=sample_percent)

    @tool
    def normalize_urls() -> str:
        """Trims the URLs, lower-cases the host and removes the 'http://' and 'www.' prefixes."""
        return run("data_transformation", transformation.normalize_urls)

    @tool
    def encode_labels() -> str:
        """Drops rows without URL or label and converts the class labels to integers."""
        return run("data_transformation", transformation.encode_labels)

    # ---- Agent 2 ---------------------------------------------------------
    @tool
    def remove_invalid() -> str:
        """Removes records whose URL has no valid host."""
        return run("data_filtering", filtering.remove_invalid)

    @tool
    def remove_duplicates() -> str:
        """Removes repeated URLs and URLs that have contradictory labels."""
        return run("data_filtering", filtering.remove_duplicates)

    @tool
    def split_train_test(test_size: float | None = None) -> str:
        """Splits the records into a training part and a test (hold-out) part, stratified by class.

        Args:
            test_size: Share of the test part, between 0 and 1, for example 0.2. Leave out for the default.
        """
        return run("data_filtering", filtering.split_train_test, test_size=test_size)

    # ---- Agent 3 ---------------------------------------------------------
    @tool
    def extract_url_features(use_scheme_features: bool | None = None) -> str:
        """Computes the numeric features of every URL in the training and the test part.

        Args:
            use_scheme_features: Only for an experiment that the task asks for by name. Normally leave it out.
        """
        return run("feature_extraction", features.extract_url_features, use_scheme_features=use_scheme_features)

    # ---- Agent 4 ---------------------------------------------------------
    @tool
    def detect_outliers(contamination: float | None = None, iqr_factor: float | None = None) -> str:
        """Marks outliers in the training data with Isolation Forest and an IQR rule. Deletes nothing.

        Args:
            contamination: Expected share of outliers for Isolation Forest, for example 0.01. Leave out for the default.
            iqr_factor: Factor of the IQR rule on the URL length, for example 3.0. Leave out for the default.
        """
        return run("outlier_detection", outliers.detect_outliers, contamination=contamination, iqr_factor=iqr_factor)

    @tool
    def remove_outliers() -> str:
        """Deletes the marked outliers from the training data. Works only after the user has approved it."""
        return run("outlier_detection", outliers.remove_outliers)

    # ---- Agent 5 ---------------------------------------------------------
    @tool
    def train_models(max_depth: int | None = None, min_samples_leaf: int | None = None,
                     n_estimators: int | None = None, var_smoothing: float | None = None) -> str:
        """Trains Naive Bayes, decision tree and random forest on the same training data.

        Args:
            max_depth: Maximum depth of the decision tree and of the trees in the forest. Leave out for the default.
            min_samples_leaf: Minimum records in a leaf of the decision tree. Leave out for the default.
            n_estimators: Number of trees in the random forest. Leave out for the default.
            var_smoothing: Variance smoothing of Naive Bayes. Leave out for the default.
        """
        return run("algorithm_execution", execution.train_models, max_depth=max_depth,
                   min_samples_leaf=min_samples_leaf, n_estimators=n_estimators, var_smoothing=var_smoothing)

    # ---- Agent 6 ---------------------------------------------------------
    @tool
    def evaluate_models(cv_folds: int | None = None) -> str:
        """Compares the three trained algorithms on the test data and runs the significance tests.

        Args:
            cv_folds: Number of cross-validation folds. Leave out for the default.
        """
        return run("evaluation", evaluation.evaluate_models, cv_folds=cv_folds)

    return {"data_transformation": [load_csv, normalize_urls, encode_labels],
            "data_filtering": [remove_invalid, remove_duplicates, split_train_test],
            "feature_extraction": [extract_url_features],
            "outlier_detection": [detect_outliers, remove_outliers],
            "algorithm_execution": [train_models],
            "evaluation": [evaluate_models]}
