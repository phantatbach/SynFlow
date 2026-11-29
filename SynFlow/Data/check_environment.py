"""Check parser imports without loading models, downloading data or requiring CUDA."""

from importlib import import_module
from importlib.metadata import version


def main() -> None:
    """Verify core parser imports before starting a corpus run."""
    for module, package in [
        ('torch', 'torch'), ('transformers', 'transformers'),
        ('frame_semantic_transformer', 'frame-semantic-transformer'),
        ('hanlp', 'hanlp'), ('stanza', 'stanza'),
        ('gensim', 'gensim'), ('pandas', 'pandas'),
        ('SynFlow.Data.frame_stanza', None), ('SynFlow.Data.hanlp_srl', None),
        ('SynFlow.Data.stanza_parse', None),
    ]:
        import_module(module)
        print(f'{module}: {version(package) if package else "import OK"}', flush=True)


if __name__ == '__main__':
    main()
