"""Verify contextual SRL lemma alignment without downloading HanLP models."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import patch

from SynFlow.Data import hanlp_srl as parser


class FakeHanLP:
    """Return contextual lemmas for repeated surface forms."""

    tasks = {'tok': None, 'lem': None, 'srl': None}

    def __call__(self, sentences: list[str], *, tasks: list[str]) -> dict[str, list]:
        """Return sentence-aligned token, lemma, and SRL outputs."""
        assert tasks == ['tok', 'lem', 'srl']
        return {
            'tok': [['They', 'saw', 'a', 'saw'] for _ in sentences],
            'lem': [['they', 'see', 'a', 'saw'] for _ in sentences],
            'srl': [[[('a saw', 'ARG1', 2, 4), ('saw', 'PRED', 1, 2),
                      ('They', 'ARG0', 0, 1)]] for _ in sentences],
        }


class HanLPSRLTests(unittest.TestCase):
    """Test token spans, ordered output, resume and strict alignment checks."""

    def test_contextual_lemmas_order_and_resume(self) -> None:
        """Repeated text gets the lemma of its token position, not a text match."""
        queue: Queue[int] = Queue()
        queue.put(0)
        with patch.object(parser, 'build_hanlp_srl_pipeline', return_value=FakeHanLP()):
            parser.init_worker(queue, 'fake')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'input' / 'sample.txt'
            source.parent.mkdir()
            text = 'They saw a saw\n\nThey saw a saw\n'
            source.write_text(text)
            task = parser.ParseTask(source, root / 'out' / 'sample.txt')
            result = parser.parse_file(task, 1, False)
            output = task.output_path.read_text()
            self.assertEqual(result.sentence_count, 2)
            self.assertIn('saw\tsee\t-\t2\t0\tPRED\t-', output)
            self.assertIn('a saw\ta saw\t-\t3\t2\tARG1\t-', output)
            self.assertLess(output.index('input_sample_1_1'), output.index('input_sample_3_1'))
            self.assertTrue(parser.parse_file(task, 1, False).skipped)
            self.assertEqual(source.read_text(), text)
            self.assertFalse(task.output_path.with_name('.sample.txt.tmp').exists())

    def test_invalid_alignment_rejected(self) -> None:
        """Malformed offsets and missing lemmas cannot silently corrupt output."""
        for span, tokens, lemmas in [
            (('word', 'PRED', 0, 2), ['word'], ['word']),
            (('word', 'PRED', 0, 1), ['word'], []),
            (('word', 'PRED', 0, 1), ['word'], [None]),
        ]:
            with self.subTest(span=span, lemmas=lemmas), self.assertRaises(ValueError):
                parser.format_frame_block('sentence', 1, [span], tokens, lemmas)

    def test_stanza_not_initialized(self) -> None:
        """Worker startup only builds HanLP."""
        from SynFlow.Data import hanlp_stanza_srl
        queue: Queue[int] = Queue()
        queue.put(0)
        with patch.object(parser, 'build_hanlp_srl_pipeline', return_value=FakeHanLP()), \
                patch.object(hanlp_stanza_srl, 'build_stanza_lemma_pipeline') as stanza:
            parser.init_worker(queue, 'fake')
            stanza.assert_not_called()


if __name__ == '__main__':
    unittest.main()
