import numpy as np

from pybrush import BrushClassifier, BrushRegressor


def model(estimator, feature_names=None, top_n=None):
    model_str = estimator.best_estimator_.get_model()

    return model_str


def complexity(est):
    return est.best_estimator_.fitness.size


hyper_params = []

brush_args_kw = {
    'verbosity'       : 2,
    'pop_size'        : 500,
    'max_gens'        : 100,
    'max_depth'       : 12,
    'max_size'        : 100,
    'max_stall'       : 25,
    'num_islands'     : 5,
    'n_jobs'          : 5,
    'initialization'  : 'uniform',
    'use_arch'        : True,
    'shuffle_split'   : False, # set to false so we can retrieve validation indexes more easily

    # brush uses lexicase sel and nsga2 survival by default

    'validation_size' : 0.30,

    'constants_simplification' : True,
    'inexact_simplification' : True,

    # Set to zero and the bandit will asume that the variation should be off
    'cx_prob'         : 1/8,
    'mutation_probs' : {
        "point":1/7,
        "insert":1/7,
        "delete":1/7,
        "subtree":2/7,
        "toggle_weight_on":1/7,
        "toggle_weight_off":1/7},

    'weights_init'    : True,
    'bandit'          : 'dummy', # 'dummy', 'thompson', 'dynamic_thompson', 'linear_thompson'
    'objectives'      : ["scorer", "size", "linear_complexity"], # 'complexity', 'linear_complexity'
    'scorer'          : 'average_precision_score', # "log", "average_precision_score", "accuracy", "balanced_accuracy"

    # "OffsetSum" and "Logistic" are on by default in classification settings
    'functions'       : [
        # arithmetic
        "Add", "Mul", "Sub", "Div",
        
        "Ceil", "Floor", # "Exp", 

        # "Aq", "Abs", "Acos", "Asin", "Atan", "Cos",
        # "Cosh", "Sin", "Sinh", "Tan", "Tanh",
        # "Log1p", "Sqrt", "Sqrtabs", "Logistic",

        "Pow", "Log", # "Square", # "Logabs",

        # logic
        "And", "Or", "Not", "Xor",

        # decision
        "Equals", "LessThan", "GreaterThan", "Leq", "Geq",

        # reductions (4 arguments)
        "Min", "Max", # "Prod", "Sum", # "Mean", "Median", "Count", "ArgMax",

        # transformation
        # "Softmax",

        # timing masks
        # "Before", "After", "During",
        
        # split
        "SplitBest", "SplitOn",

        # terminals
        "MeanLabel", "Constant", "Terminal",
    ]
}

updated_args_kw = brush_args_kw.copy()
updated_args_kw['scorer'] = 'average_precision_score'

clf = BrushClassifier(
    **updated_args_kw
) 

updated_args_kw['scorer'] = 'mse'
reg = BrushRegressor(
    **updated_args_kw
) 

name = 'Brush_noMAB'