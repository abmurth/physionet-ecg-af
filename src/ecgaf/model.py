"""The classifier, and the feature-set switches used for ablation experiments.

Input matrix layout (built by scripts/02_extract_features.py):

    [ hand-designed features | beat template (195 samples) ]

The pipeline passes the chosen hand-designed columns straight through and
compresses the template with PCA. Because PCA lives *inside* the pipeline, it
is re-fitted on the training folds only during cross-validation. Fitting it on
all the data first would leak information from the test fold.
"""

from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Feature groups are picked by column-name prefix (see features.py).
GROUPS = {"rr": "rr_", "morph": "m_", "spectral": "s_", "quality": "q_"}


def build_model(feature_names, groups=("rr", "morph", "spectral", "quality"),
                pca_components=8, kind="gbm", seed=0):
    """Build an unfitted pipeline.

    groups          which hand-designed feature groups to use
    pca_components  how many PCA numbers to keep from the template (0 = none)
    kind            "gbm" (gradient-boosted trees) or "logreg" (linear baseline)
    """
    prefixes = tuple(GROUPS[g] for g in groups)
    hand_cols = [i for i, n in enumerate(feature_names) if n.startswith(prefixes)]
    template_cols = list(range(len(feature_names), len(feature_names) + _template_len()))

    steps = []
    if hand_cols:
        steps.append(("hand", "passthrough", hand_cols))
    if pca_components:
        steps.append(("pca", PCA(n_components=pca_components, random_state=seed), template_cols))
    columns = ColumnTransformer(steps)

    if kind == "logreg":
        # Linear models need missing values filled and features on one scale.
        return make_pipeline(columns, SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
    # Gradient-boosted trees handle missing values and mixed scales natively.
    # class_weight="balanced" stops the model ignoring the rare classes.
    return make_pipeline(columns, HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=seed))


def _template_len():
    from .features import TEMPLATE_LEN
    return TEMPLATE_LEN
