# Zero-day few-shot evaluation - CLI script
# Usage: .\run_zero_day_evaluation.ps1

python zero_day_few_shot_evaluation.py --data_path preprocessed_data/nsl_kdd/nsl_kdd_r2l_zero_day.pkl --n_support_range 5 10 15 --include_zero_day_in_support --n_support_zero_day 5 --n_runs 5 --support_set_mode all_classes --attack_threshold 0.35 --normal_bias 0.1
