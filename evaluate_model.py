import json
import os
import sys
import pickle
import time
import re
import argparse
import importlib

import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (accuracy_score, precision_score, balanced_accuracy_score,
                             average_precision_score, roc_auc_score, mean_squared_error,
                             r2_score)
import add_scores


def get_top_k_features(X, y, k=10):
    from sklearn import feature_selection
    
    if y.ndim == 2:
        y = y[:, 0]
    if X.shape[1] <= k:
        return [i for i in range(X.shape[1])]
    else:
        kbest = feature_selection.SelectKBest(feature_selection.r_regression, k=k)
        kbest.fit(X, y)
        scores = kbest.scores_
        top_features = np.argsort(-np.abs(scores))
        print("keeping only the top-{} features. Order was {}".format(k, top_features))

        # It will return indexes!
        return list(top_features[:k])


def read_data(
    max_samples,
    target,
    fold_n, 
    repeat,
    scale,
    all_feature,
    data_dir,
    random_state,
):
    """Read in data, setup training and test sets"""

    # Loading different processed data
    df = None
    if ('score' in target) or ('heuristic' in target): # MIMIC-IV-ED tasks
        df = pd.read_csv(data_dir+"/score_prediction/df_master.csv.gz", compression='gzip', header=0, index_col=None)

        df = df.drop(columns=[
            # identifiers
            'index', 'subject_id', 'hadm_id', 'stay_id',
            
            # datetime objects
            'intime', 'outtime', 'disposition', 'anchor_year', 'anchor_age', 'dod', 'admittime',
            'dischtime', 'deathtime', 'edregtime', 'edouttime', 'in_year', 'ed_los',
            'intime_icu', 'time_to_icu_transfer',
            
            # Categorical features 
            'gender', 'race', 'insurance', 'ethnicity', 'arrival_transport',
            'outcome_inhospital_mortality', 'chiefcomplaint',
        ])
        
        df = df.drop(columns=[ # remove ed columns to predict triage admission --- doesnt make sense
            'ed_temperature_last', 'ed_heartrate_last', 'ed_resprate_last',
            'ed_o2sat_last', 'ed_sbp_last', 'ed_dbp_last', 'ed_pain_last'
        ])

        df = df.dropna()
        
        X, y = None, None

        if max_samples is not None and max_samples < df.shape[0]:
            df = df.sample(max_samples, random_state=42) # this random_state is fixed

        if target == 'score_triage_MAP':
            df, relevant_features, task = add_scores.add_score_triage_MAP(df)
            X = df.drop(columns=['score_triage_MAP'])
            y = df['score_triage_MAP']

        elif target == 'score_CCI':
            df, relevant_features, task = add_scores.add_score_CCI(df)
            X = df.drop(columns=['score_CCI'])
            y = df['score_CCI']

        elif target == 'score_CART':
            df, relevant_features, task = add_scores.add_score_CART(df)
            X = df.drop(columns=['score_CART'])
            y = df['score_CART']
        
        elif target == 'score_MEWS':
            df, relevant_features, task = add_scores.add_score_MEWS(df)
            X = df.drop(columns=['score_MEWS'])
            y = df['score_MEWS']

        elif target == 'heuristic_CART_deterioration':
            df, relevant_features, task = add_scores.add_heuristic_CART_deterioration(df)
            # Removing target and highly-correlated features
            X = df.drop(columns=['heuristic_CART_deterioration'])
            y = df['heuristic_CART_deterioration']

        elif target == 'heuristic_MEWS_deterioration':
            df, relevant_features, task = add_scores.add_heuristic_MEWS_deterioration(df)
            # Removing target and highly-correlated features
            X = df.drop(columns=['heuristic_MEWS_deterioration'])
            y = df['heuristic_MEWS_deterioration']
        
        elif target == 'heuristic_MAP_high_risk':
            df, relevant_features, task = add_scores.add_heuristic_MAP_high_risk(df)
            # Removing target and highly-correlated features
            X = df.drop(columns=['heuristic_MAP_high_risk'])
            y = df['heuristic_MAP_high_risk']
        else:
            Exception(f'Unknown target {target}!')
    else:
        Exception(f'Unknown problem {target}!')

    # workaround for brush. TODO: remove it later if I improve how it handles bools
    X = X.astype(float)

    # Filtering subset of features
    if not all_feature:
        X = X[relevant_features]

    kf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    if task == "classification":
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    for i, (train_index, test_index) in enumerate(kf.split(X, y)):
        if i == fold_n-1:
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]
            break

    if scale:
        columns = X_train.columns

        # scl = StandardScaler().fit(X_train)
        scl = MinMaxScaler().fit(X_train)

        X_train = scl.transform(X_train.values)
        X_test = scl.transform(X_test.values)

        X_train = pd.DataFrame(X_train, columns=columns)
        X_test = pd.DataFrame(X_test, columns=columns)

    return X_train, y_train, X_test, y_test, task


def evaluate_model(
    ml,
    max_samples,
    target,
    fold_n,
    random_state,
    rdir,
    repeat,
    scale,
    all_feature,
    prompt_richness,
    data_dir="./",
):
    """Evaluates estimator by training and predicting on the target."""

    # import algorithm
    print("import from", "models." + ml)
    algorithm = importlib.__import__(
        "models." + ml, globals(), locals(), ["clf", "name"]
    )

    print("algorithm:", algorithm.name, algorithm.clf)

    os.makedirs(rdir, exist_ok=True)

    X_train, y_train, X_test, y_test, task = read_data(
        max_samples, target, fold_n, repeat, scale, all_feature, data_dir, random_state
    )

    # Handling special cases
    if algorithm.name == "ITEA" and X_train.shape[1]>10:
        top_features = get_top_k_features(X_train, y_train, 10)
        print(f"Using top 10 features with ITEA: {top_features}")
        X_train = X_train.iloc[:, top_features]
        X_test  = X_test.iloc[:, top_features]

    feature_names = X_train.columns
    
    if algorithm.name == "PSTree": # and task == "classification":
        # print(f"Ignoring classification problems with PSTree")
        # return
        X_train = X_train.values
        X_test = X_test.values
        y_train = y_train.values
        y_test = y_test.values

    if task == "classification" and hasattr(algorithm, "clf"):
        estimator = algorithm.clf
    elif task == "regression" and hasattr(algorithm, "reg"):
        estimator = algorithm.reg
    else:
        raise Exception("The model does not implement any compatible estimator")

    # set random states
    if hasattr(estimator, "random_state"):
        estimator.random_state = random_state
    elif hasattr(estimator, "seed"):
        estimator.seed = random_state

    if 'hyper_params' not in dir(algorithm):
        algorithm.hyper_params = []

    print('hyperparams:',algorithm.hyper_params)

    grid_time = -1
    if len(algorithm.hyper_params)>0: # we need at least two hp configurations to do cv
        algorithm.hyper_params += [{}] # Adding default configuration to the searchspace

        print('Starting to tune...')

        grid_search = GridSearchCV(
            estimator=estimator,
            param_grid=algorithm.hyper_params,
            refit=False, # refit final model with best params, creating best_estimator_
            pre_dispatch=1,
            n_jobs=1,
            verbose=1,
            cv=3
        )

        t0t = time.time()
        grid_search.fit(X_train, y_train)
            
        # Extracting the nested structure and fitting the final model with entire training partition
        estimator.set_params(**grid_search.best_params_)

        grid_time = time.time() - t0t
        print('Tuning time measure:', grid_time)
        
    print("fitting to all data...")
    t0t = time.time()

    estimator.fit(X_train, y_train)

    fit_time = time.time() - t0t
    print("Training time measure:", fit_time)

    if type(estimator).__name__ == "GridSearchCV":
        estimator = estimator.best_estimator_

    # get scores
    results = {}

    y_pred = estimator.predict(X_test)
    scorers = [mean_squared_error,r2_score]
    if task == "classification":
        y_pred_proba = estimator.predict_proba(X_test)[:, 1]
        scorers = [accuracy_score, precision_score, average_precision_score,
                   roc_auc_score, balanced_accuracy_score]

    for X, y, part in zip([X_train, X_test], [y_train, y_test], ["_train", "_test"]):
        for scorer in scorers:
            col = scorer.__name__ + part
            print(col)

            try:
                if scorer in [average_precision_score, roc_auc_score]:
                    results[col] = scorer(y, estimator.predict_proba(X)[:, 1])
                else:
                    results[col] = scorer(y, estimator.predict(X))
            except ValueError:
                results[col] = np.nan

    results["model"] = algorithm.name
    results["model_str"] = algorithm.model(estimator, feature_names)
    results["complexity"] = algorithm.complexity(estimator)
    results["target"] = target
    results["task"] = task
    results["fold_n"] = fold_n
    results["repeat"] = repeat
    results["random_state"] = random_state
    results["scale"] = scale
    results["all_feature"] = all_feature
    results["prompt_richness"] = prompt_richness
    results["fit_time"] = fit_time
    results["grid_time"] = grid_time
    
    print("results:", results)

    # last ones to be added
    results["pred"] = y_pred.tolist()
    if task == "classification":
        results["pred_proba"] = y_pred_proba.tolist()

    filename = (
        rdir
        + "/"
        + "_".join(
            [
                str(scale),
                str(all_feature),
                str(prompt_richness),
                str(repeat),
                str(fold_n),
                str(random_state),
            ]
        )
    )

    with open(f"{filename}.json", "w") as out:
        json.dump(results, out, indent=4)

    if grid_time > 0:
        pd.DataFrame(grid_search.cv_results_).to_csv(
            f'{filename}_gridsearchCV_log.csv', index=False)

    return estimator, results


################################################################################
# main entry point
################################################################################

if __name__ == "__main__":
    # parse command line arguments
    parser = argparse.ArgumentParser(
        description="Evaluate a method on a dataset.", add_help=True
    )
    parser.add_argument(
        "-max_samples",
        action="store",
        dest="MAX_SAMPLES",
        default=10_000,
        type=int,
        help="Maximum number of samples to use. Set to None to ignore",
    )
    parser.add_argument(
        "-ml",
        action="store",
        dest="ML",
        default=None,
        type=str,
        help="Name of estimator (with matching file in methods/)",
    )
    parser.add_argument(
        "-rdir",
        action="store",
        dest="RDIR",
        default=None,
        type=str,
        help="Name of save file",
    )
    parser.add_argument(
        "-seed",
        action="store",
        dest="RANDOM_STATE",
        default=None,
        type=int,
        help="Seed / trial",
    )
    parser.add_argument(
        "-repeat",
        action="store",
        dest="REPEAT",
        default=1,
        type=int,
        help="repetition number",
    )
    parser.add_argument(
        "-fold_n",
        action="store",
        dest="FOLD_N",
        default=None,
        type=int,
        help="number of CV fold in a 5-fold split"
    )
    parser.add_argument(
        "--scale_data",
        action="store_true",
        dest="SCALE",
        help="Wether if we should scale the data",
    )
    parser.add_argument(
        "--all-features",
        action="store_true",
        dest="ALL_FEATURE",
        help="Use all features instead of only the features used for generating the label",
    )
    parser.add_argument(
        "--prompt-richness",
        action="store_true",
        dest="PROMPT_RICHNESS",
        help="Whether if the prompt should contain detailed information about the phenotype. Ignored if the model is not an OpenAI classifier",
    )
    parser.add_argument(
        "-target",
        action="store",
        dest="TARGET",
        default=None,
        type=str,
        help="endpoint name",
        choices=[
            # It is possible to achieve perfect performance on scores
            "score_triage_MAP",
            "score_CCI",
            "score_CART",
            "score_MEWS",

            # Heuristics may not be fully represented with the data, thus perfect scores are not guaranteed
            "heuristic_CART_deterioration",
            "heuristic_MEWS_deterioration",
            "heuristic_MAP_high_risk",
        ],
    )
    parser.add_argument(
        "-datadir",
        action="store",
        dest="DDIR",
        default="./",
        type=str,
        help="input data directory",
    )

    args = parser.parse_args()
    print(args)

    evaluate_model(
        args.ML,
        args.MAX_SAMPLES,
        args.TARGET,
        args.FOLD_N,
        args.RANDOM_STATE,
        args.RDIR,
        args.REPEAT,
        args.SCALE,
        args.ALL_FEATURE,
        args.PROMPT_RICHNESS,
        data_dir=args.DDIR,
    )