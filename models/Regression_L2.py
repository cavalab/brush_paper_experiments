import numpy as np         

from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def model(estimator, feature_names=None, top_n=None):
    # Get the actual estimator object
    model = estimator['est']
    
    coefs = model.coef_[0] if model.coef_.ndim > 1 else model.coef_

    # Combine feature names and coefficients
    if feature_names is None:
        feature_names = [f"x_{i}" for i in range(len(coefs))]

    if top_n is None:
        top_n = len(feature_names)
    
    top_n = np.minimum(top_n, len(feature_names))
    
    feature_coef_pairs = list(zip(feature_names, coefs))

    sorted_pairs = sorted(feature_coef_pairs, key=lambda x: abs(x[1]), reverse=True)

    summary = "Logistic reg. weights:\n"
    for feature, coef in sorted_pairs[:top_n]:
        summary += f"    {coef:.2f}*{feature} +\n"

    intercept = model.intercept_[0] if isinstance(model.intercept_, np.ndarray) else model.intercept_
    
    return summary + f"    {intercept:.2f}"
    

def complexity(estimator):
    model = estimator.named_steps["est"]

    # Ensure the model has coefficients
    if not hasattr(model, 'coef_'):
        return 0

    coefs = model.coef_[0] if model.coef_.ndim > 1 else model.coef_

    nonzero_count = np.count_nonzero(coefs)

    # Each nonzero term: 3 operations (multiply, var, add), plus one less add for chaining
    if nonzero_count == 0:
        return 0

    return 3 * nonzero_count + (nonzero_count - 1)


clf_hyper_params = [
    {'solver':'liblinear'}
]

reg_hyper_params = []

clf = Pipeline([
    ('prep', StandardScaler()),
    ('est', LogisticRegression(penalty='l2'))
])

reg = Pipeline([
    ('prep', StandardScaler()),
    ('est', Ridge())
])

name = 'LR L2'