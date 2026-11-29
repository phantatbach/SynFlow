"""Check selective model preparation without network access or model loading."""

from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[2] / 'SynFlow' / 'Data' / 'download_models.py'
spec = importlib.util.spec_from_file_location('download_models', SCRIPT)
assert spec is not None and spec.loader is not None
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


class DownloadTests(unittest.TestCase):
    """Ensure each preload profile uses the expected CPU-only loaders."""

    def test_none(self) -> None:
        with patch.object(sys, 'argv', ['download', '--models', 'none']):
            loader.main()

    def test_frame_includes_stanza(self) -> None:
        frame = Mock()
        stanza = SimpleNamespace(download=Mock())
        modules = {'frame_semantic_transformer': SimpleNamespace(FrameSemanticTransformer=frame),
                   'stanza': stanza}
        with patch.object(sys, 'argv', ['download', '--models', 'frame']), \
                patch.dict(sys.modules, modules), \
                patch.dict(os.environ, {'STANZA_RESOURCES_DIR': '/models/stanza'}):
            loader.main()
        self.assertEqual([call.args[0] for call in frame.call_args_list], ['base', 'small'])
        self.assertTrue(all(call.kwargs['use_gpu'] is False for call in frame.call_args_list))
        stanza.download.assert_called_once()
        self.assertEqual(stanza.download.call_args.kwargs['model_dir'], '/models/stanza')

    def test_hanlp(self) -> None:
        hanlp = SimpleNamespace(load=Mock(), pretrained=SimpleNamespace(mtl=SimpleNamespace(
            EN_TOK_LEM_POS_NER_SRL_UDEP_SDP_CON_MODERNBERT_LARGE='model-url',
        )))
        with patch.object(sys, 'argv', ['download', '--models', 'hanlp']), \
                patch.dict(sys.modules, {'hanlp': hanlp}):
            loader.main()
        hanlp.load.assert_called_once_with('model-url', devices=-1)


if __name__ == '__main__':
    unittest.main()
