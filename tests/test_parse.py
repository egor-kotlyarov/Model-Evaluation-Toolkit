import pytest

from parse import parse, resolve, validate
from schemas import MODEL_SCHEMA


def test_parse_model(tmp_path):
    path = tmp_path / 'model.toml'
    path.write_text("""
[model]
name = "MLP"
version = "1"
[input]
shape = [2]
[[layers]]
type = "linear"
out = 1
""")
    data = parse(path)
    validate(data, MODEL_SCHEMA)
    assert data['layers'] == [{'type': 'linear', 'out': 1}]


def test_missing_file(tmp_path):
    with pytest.raises(SystemExit, match='File not found.*missing.toml'):
        parse(tmp_path / 'missing.toml')


def test_malformed_toml(tmp_path):
    path = tmp_path / 'bad.toml'
    path.write_text('[model')
    with pytest.raises(SystemExit, match='^error:'):
        parse(path)


@pytest.mark.parametrize('section, message', [
    ({}, "Missing required field 'training.epochs'"),
    ([], "Section 'training' must be a dictionary"),
    ({'epochs': True}, "Field 'training.epochs' must be of type int"),
    ({'epochs': 1, 'batch': 2}, "Unknown field 'training.batch'"),
    ({'epochs': 1, '@seed': 3}, "Unknown field 'training.@seed'"),
    ({'epochs': 1, 'seed': '3'}, "Field 'training.seed' must be of type int"),
])
def test_invalid_section(section, message):
    schema = {'training': {'epochs': int, '@seed': int}}
    with pytest.raises(SystemExit) as exc:
        validate({'training': section}, schema)
    assert exc.value.code == 'error: ' + message


@pytest.mark.parametrize('prefix', ['$', '&'])
def test_resolve_dimension(prefix):
    layer = {'type': 'linear', 'out': prefix + 'width', 'bias': False}
    resolve({'dimensions': {'width': 16}, 'layers': [layer]})
    assert layer == {'type': 'linear', 'out': 16, 'bias': False}


def test_missing_dimension():
    with pytest.raises(SystemExit, match='Unknown dimension.*width'):
        resolve({'layers': [{'type': 'linear', 'out': '$width'}]})


def test_type_cannot_reference_dimension():
    with pytest.raises(SystemExit, match='Layer type cannot reference'):
        resolve({'dimensions': {'width': 8}, 'layers': [{'type': '$width'}]})
