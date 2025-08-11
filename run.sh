#!/bin/bash

# printing/Cleaning all log and debug files for all experiment folders
# find . -regex './results/.*/Brush/.*' -type f -delete

# your slurm queue name, if applicable. to run locally --- instead of using slurm --- just use the -local flag
queue="" 

rdir="results"

# number of jobs = ~n trials X n folds X n targets X n models
# --scale_data --> will do what it says

# It will always split data into 5 folds

# Models and targets should be a comma-separated string with possible values, no spaces

# prompt-richness is redundant for non-llm models. Avoid running experiments 
# with different combinations of this flag if there is no LLMs in the benchmark.

python submit_jobs.py \
    -n_trials 5 \
    -n_jobs 50 \
    -fold_ns [1,2,3,4,5] \
    -models "PSTree,Brush,Brush_wo_split,Regression_L2,DecisionTree,RandomForest,FEAT" \
    -data-dir $(pwd)/processed/ \
    -results_dir $rdir \
    -max_samples 10000 \
    -targets "score_triage_MAP,score_CART,score_MEWS,heuristic_CART_deterioration,heuristic_MEWS_deterioration,heuristic_MAP_high_risk" \
    -all_features [True] \
    -prompt_richnesses [False] \
    -local True 
