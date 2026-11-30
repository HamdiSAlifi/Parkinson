from src.data_prep import GROUP, feature_names, group_split, load_data


def test_shape_and_features():
    df = load_data()
    assert df.shape == (5875, 22)
    assert len(feature_names(df)) == 17


def test_no_subject_leakage():
    train, test = group_split(load_data())
    assert not set(train[GROUP]) & set(test[GROUP])
