from src.evaluation import metrics
from src.modeling import model_definitions


def test_seven_models():
    assert len(model_definitions()) == 7


def test_perfect_prediction():
    assert metrics([1, 2, 3], [1, 2, 3]) == {"MAE": 0.0, "RMSE": 0.0, "R2": 1.0}
