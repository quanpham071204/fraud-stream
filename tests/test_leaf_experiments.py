import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('leaf_experiments', Path(__file__).resolve().parents[1]/'scripts'/'explore_leaf_prediction.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_matrix_and_baselines():
    assert len(set(m.CONFIGS_LEAF.values())) == 6
    assert m.CONFIGS_LEAF[m.BASELINE['hat']] == ('mc', False)
    assert m.CONFIGS_LEAF[m.BASELINE['arf']] == ('nba', False)


def test_night_boundaries():
    frame = pd.DataFrame({'hour_of_day':[0,8,9,20,21,23]})
    assert m.add_night(frame).is_night.tolist() == [1,1,0,0,1,1]
    assert 'is_night' not in frame


def test_suffix_guard():
    t0 = pd.Timestamp('2020-01-10')
    splits = SimpleNamespace(t0=t0)
    m.assert_prefix(pd.DataFrame({m.TIME_COL:[t0-pd.Timedelta(hours=1)]}),splits)
    with pytest.raises(ValueError):
        m.assert_prefix(pd.DataFrame({m.TIME_COL:[t0]}),splits)


@pytest.mark.parametrize('experiment', list(m.CONFIGS_LEAF))
def test_models_keep_parameters(experiment):
    hat={'split_criterion':'gini','grace_period':100,'leaf_prediction':'mc','max_share_to_split':1.0}
    arf={'n_models':15,'max_features':2,'lambda_value':2,'grace_period':50}
    h=m.make_model('hat',hat,experiment,3,100)
    a=m.make_model('arf',arf,experiment,3,100)
    assert h.leaf_prediction == a.leaf_prediction == m.CONFIGS_LEAF[experiment][0]
    assert h.grace_period==100 and h.max_share_to_split==1.0
    assert a.n_models==15 and a.max_features==2 and a.lambda_value==2 and a.grace_period==50
    assert hat['leaf_prediction']=='mc' and 'leaf_prediction' not in arf
