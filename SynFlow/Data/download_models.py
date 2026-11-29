"""Download parser models into the reusable model cache used by the parsers."""

import argparse
import gc
import os


def main() -> None:
    """Download the selected parser assets without using a GPU."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', choices=['none', 'frame', 'hanlp', 'stanza', 'all'], default='none')
    args = parser.parse_args()
    if args.models in {'frame', 'all'}:
        from frame_semantic_transformer import FrameSemanticTransformer

        for name in ['base', 'small']:
            model = FrameSemanticTransformer(name, use_gpu=False)
            model.setup()
            del model
            gc.collect()
    if args.models in {'hanlp', 'all'}:
        import hanlp

        model = hanlp.load(
            hanlp.pretrained.mtl.EN_TOK_LEM_POS_NER_SRL_UDEP_SDP_CON_MODERNBERT_LARGE,
            devices=-1,
        )
        del model
        gc.collect()
    if args.models in {'stanza', 'frame', 'all'}:
        import stanza

        stanza.download(
            'en', model_dir=os.environ.get('STANZA_RESOURCES_DIR', os.path.expanduser('~/stanza_resources')), package='ewt',
            processors='tokenize,mwt,pos,lemma,depparse',
        )


if __name__ == '__main__':
    main()
