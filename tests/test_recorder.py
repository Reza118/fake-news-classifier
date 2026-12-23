import pandas as pd
import pytest

from fake_news.experiments.recorder import record_experiment

def test_record_experiment_adds_new_record():
    record = {
            'experiment_id': 1,
            'experiment_name': 'baseline',
            'model': 'LogisticRegression',
            'features': 'TF-IDF',
            'preprocessing': 'lowercase',
        }
    y_t = [0, 1, 0, 1]
    y_p = [0, 1, 1, 1]
    runtime = 2.5
    
    exp_rsults = pd.DataFrame(columns=[
        'experiment_id',
        'experiment_name',
        'model',
        'features',
        'preprocessing',
        'accuracy',
        'precision',
        'recall',
        'f1',
        'errors',
        'runtime'
    ])
    result_df = record_experiment(
                      experiment_results=exp_rsults,
                      exp_name=record['experiment_name'],
                      model_name=record['model'],
                      features=record['features'],
                      preprocessing=record['preprocessing'],
                      y_true=y_t,
                      y_pred=y_p,
                      runtime=runtime)

    assert result_df.shape == (1, 11)
    assert result_df.iloc[0]['experiment_name'] == 'baseline'
    assert result_df.iloc[0]['model'] == 'LogisticRegression'
    assert result_df.iloc[0]['errors'] == 1


def test_record_experiment_preserves_existing_records():
    record_0 = {
                'experiment_id': 1,
                'experiment_name': 'baseline',
                'model': 'LogisticRegression',
                'features': 'TF-IDF',
                'preprocessing': 'lowercase',
            }
    y_t_0 = [0, 1, 0, 1]
    y_p_0 = [0, 1, 1, 1]
    runtime_0 = 2.5
    
    exp_rsults = pd.DataFrame(columns=[
        'experiment_id',
        'experiment_name',
        'model',
        'features',
        'preprocessing',
        'accuracy',
        'precision',
        'recall',
        'f1',
        'errors',
        'runtime'
    ])
    result_df_0 = record_experiment(
                        experiment_results=exp_rsults,
                        exp_name=record_0['experiment_name'],
                        model_name=record_0['model'],
                        features=record_0['features'],
                        preprocessing=record_0['preprocessing'],
                        y_true=y_t_0,
                        y_pred=y_p_0,
                        runtime=runtime_0)

    record_1 = {
                    'experiment_id': 2,
                    'experiment_name': 'reuters_ablate',
                    'model': 'LinearSVC',
                    'features': 'BOW',
                    'preprocessing': 'punctuation',
                }
    y_t_1 = [0, 1, 0, 1]
    y_p_1 = [0, 1, 1, 1]
    runtime_1 = 2.6

    result_df_1 = record_experiment(
                            experiment_results=result_df_0,
                            exp_name=record_1['experiment_name'],
                            model_name=record_1['model'],
                            features=record_1['features'],
                            preprocessing=record_1['preprocessing'],
                            y_true=y_t_1,
                            y_pred=y_p_1,
                            runtime=runtime_1)
    
    assert result_df_1.shape == (2, 11)
    assert result_df_1.iloc[0]['experiment_name'] == 'baseline'
    assert result_df_1.iloc[0]['model'] == 'LogisticRegression'
    assert result_df_1.iloc[0]['errors'] == 1

    assert result_df_1.iloc[1]['experiment_name'] == 'reuters_ablate'
    assert result_df_1.iloc[1]['model'] == 'LinearSVC'

def test_record_experiment_calculates_metrics_correctly():

    record = {
                'experiment_id': 1,
                'experiment_name': 'baseline',
                'model': 'LogisticRegression',
                'features': 'TF-IDF',
                'preprocessing': 'lowercase',
            }
    y_t = [0, 1, 0, 1]
    y_p = [0, 1, 1, 1]

    runtime = 2.5
    
    exp_rsults = pd.DataFrame(columns=[
        'experiment_id',
        'experiment_name',
        'model',
        'features',
        'preprocessing',
        'accuracy',
        'precision',
        'recall',
        'f1',
        'errors',
        'runtime'
    ])
    result_df = record_experiment(
                        experiment_results=exp_rsults,
                        exp_name=record['experiment_name'],
                        model_name=record['model'],
                        features=record['features'],
                        preprocessing=record['preprocessing'],
                        y_true=y_t,
                        y_pred=y_p,
                        runtime=runtime)
    
    assert result_df.iloc[0]['accuracy'] == 0.75
    assert result_df.iloc[0]['precision'] == pytest.approx(0.6666, abs=0.0001)
    assert result_df.iloc[0]['recall'] == 1.0
    assert result_df.iloc[0]['f1'] == 0.8
    assert result_df.iloc[0]['errors'] == 1

def test_record_experiment_calculates_metrics_correctly_edgeconditions():

    record = {
                'experiment_id': 1,
                'experiment_name': 'baseline',
                'model': 'LogisticRegression',
                'features': 'TF-IDF',
                'preprocessing': 'lowercase',
            }
    y_t = [0, 1, 0, 1]
    y_p = [0, 1, 0, 1]

    runtime = 2.5
    
    exp_rsults = pd.DataFrame(columns=[
        'experiment_id',
        'experiment_name',
        'model',
        'features',
        'preprocessing',
        'accuracy',
        'precision',
        'recall',
        'f1',
        'errors',
        'runtime'
    ])
    result_df = record_experiment(
                        experiment_results=exp_rsults,
                        exp_name=record['experiment_name'],
                        model_name=record['model'],
                        features=record['features'],
                        preprocessing=record['preprocessing'],
                        y_true=y_t,
                        y_pred=y_p,
                        runtime=runtime)
    
    assert result_df.iloc[0]['accuracy'] == 1
    assert result_df.iloc[0]['precision'] == pytest.approx(1.0, abs=0.0001)
    assert result_df.iloc[0]['recall'] == 1.0
    assert result_df.iloc[0]['f1'] == 1.0
    assert result_df.iloc[0]['errors'] == 0