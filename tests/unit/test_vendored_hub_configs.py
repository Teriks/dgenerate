import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import dgenerate  # noqa: F401  applies patches
import dgenerate.vendoredhubconfigs as _vendored
import huggingface_hub


class TestVendoredHubConfigDedup(unittest.TestCase):
    def test_duplicate_tokenizer_payloads_are_stored_once(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory)
            payload = b'{"same": true}'
            for repo in ('models--org--one', 'models--org--two'):
                tokenizer = hub / repo / 'tokenizer'
                tokenizer.mkdir(parents=True)
                (tokenizer / 'tokenizer.json').write_bytes(payload)
                (tokenizer / 'tokenizer_config.json').write_text('{}', encoding='utf-8')

            stats = _vendored.dedup_tokenizer_payloads(hub)
            digest = hashlib.sha256(payload).hexdigest()

            self.assertEqual(stats['blobs'], 1)
            self.assertEqual(stats['index_entries'], 2)
            self.assertTrue((hub / 'blobs' / digest).is_file())
            self.assertFalse((hub / 'models--org--one' / 'tokenizer' / 'tokenizer.json').exists())
            self.assertTrue((hub / 'models--org--one' / 'tokenizer' / 'tokenizer_config.json').is_file())

            index = json.loads((hub / 'tokenizer_index.json').read_text(encoding='utf-8'))
            self.assertEqual(index['models--org--one/tokenizer/tokenizer.json'], digest)
            self.assertEqual(index['models--org--two/tokenizer/tokenizer.json'], digest)

    def test_materialize_restores_tokenizer_files(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory)
            cache = Path(directory) / 'cache'
            payload = b'vocab-bytes'
            repo = hub / 'models--org--demo' / 'tokenizer'
            repo.mkdir(parents=True)
            (repo / 'vocab.json').write_bytes(payload)
            (repo / 'tokenizer_config.json').write_text('{}', encoding='utf-8')
            _vendored.dedup_tokenizer_payloads(hub)

            previous = os.environ.get('DGENERATE_CACHE')
            os.environ['DGENERATE_CACHE'] = str(cache)
            try:
                resolved = _vendored.resolve_vendored_file(
                    'org/demo', 'vocab.json', subfolder='tokenizer', hub_dir=hub)
                materialized = Path(_vendored.materialize_vendored_repo('org/demo', hub_dir=hub))
            finally:
                if previous is None:
                    os.environ.pop('DGENERATE_CACHE', None)
                else:
                    os.environ['DGENERATE_CACHE'] = previous

            self.assertIsNotNone(resolved)
            self.assertEqual(Path(resolved).read_bytes(), payload)
            self.assertEqual((materialized / 'tokenizer' / 'vocab.json').read_bytes(), payload)
            self.assertTrue((materialized / 'tokenizer' / 'tokenizer_config.json').is_file())

    def test_cache_invalidates_when_a_config_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory)
            cache = Path(directory) / 'cache'
            repo = hub / 'models--org--demo' / 'tokenizer'
            repo.mkdir(parents=True)
            (repo / 'vocab.json').write_bytes(b'vocab-bytes')
            config = repo / 'tokenizer_config.json'
            config.write_text('{"v": 1}', encoding='utf-8')
            _vendored.dedup_tokenizer_payloads(hub)

            previous = os.environ.get('DGENERATE_CACHE')
            os.environ['DGENERATE_CACHE'] = str(cache)
            try:
                first = Path(_vendored.materialize_vendored_repo('org/demo', hub_dir=hub))
                self.assertEqual(
                    (first / 'tokenizer' / 'tokenizer_config.json').read_text(encoding='utf-8'),
                    '{"v": 1}')
                config.write_text('{"v": 2}', encoding='utf-8')
                second = Path(_vendored.materialize_vendored_repo('org/demo', hub_dir=hub))
            finally:
                if previous is None:
                    os.environ.pop('DGENERATE_CACHE', None)
                else:
                    os.environ['DGENERATE_CACHE'] = previous

            self.assertNotEqual(first, second)
            self.assertEqual(
                (second / 'tokenizer' / 'tokenizer_config.json').read_text(encoding='utf-8'),
                '{"v": 2}')

    def test_cache_hit_requires_config_files(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory)
            cache = Path(directory) / 'cache'
            repo = hub / 'models--org--demo' / 'tokenizer'
            repo.mkdir(parents=True)
            (repo / 'vocab.json').write_bytes(b'vocab-bytes')
            (repo / 'tokenizer_config.json').write_text('{}', encoding='utf-8')
            _vendored.dedup_tokenizer_payloads(hub)

            previous = os.environ.get('DGENERATE_CACHE')
            os.environ['DGENERATE_CACHE'] = str(cache)
            try:
                materialized = Path(_vendored.materialize_vendored_repo('org/demo', hub_dir=hub))
                (materialized / 'tokenizer' / 'tokenizer_config.json').unlink()
                restored = Path(_vendored.materialize_vendored_repo('org/demo', hub_dir=hub))
            finally:
                if previous is None:
                    os.environ.pop('DGENERATE_CACHE', None)
                else:
                    os.environ['DGENERATE_CACHE'] = previous

            self.assertTrue((restored / 'tokenizer' / 'tokenizer_config.json').is_file())
            self.assertTrue((restored / 'tokenizer' / 'vocab.json').is_file())

    def test_missing_tokenizer_blob_is_not_swallowed(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory)
            repo = hub / 'models--org--demo' / 'tokenizer'
            repo.mkdir(parents=True)
            (repo / 'tokenizer_config.json').write_text('{}', encoding='utf-8')
            digest = 'ab' * 32
            (hub / 'tokenizer_index.json').write_text(
                json.dumps({'models--org--demo/tokenizer/vocab.txt': digest}),
                encoding='utf-8')
            (hub / 'blobs').mkdir()

            with self.assertRaises(FileNotFoundError):
                _vendored.resolve_vendored_file(
                    'org/demo', 'vocab.txt', subfolder='tokenizer', hub_dir=hub)


class TestVendoredTokenizerLookup(unittest.TestCase):
    def test_wan_tokenizer_json_is_served_from_the_blob_store(self):
        path = huggingface_hub.hf_hub_download(
            'Wan-AI/Wan2.1-T2V-1.3B-Diffusers',
            filename='tokenizer.json',
            subfolder='tokenizer',
            local_files_only=True,
        )
        self.assertTrue(os.path.isfile(path))
        self.assertGreater(os.path.getsize(path), 1024 * 1024)

        packaged = (
            Path(_vendored.HUB_CONFIGS_DIR)
            / 'models--Wan-AI--Wan2.1-T2V-1.3B-Diffusers'
            / 'tokenizer'
            / 'tokenizer.json'
        )
        self.assertFalse(packaged.exists())

    def test_packaged_wan_tokenizer_copies_are_gone(self):
        hub = Path(_vendored.HUB_CONFIGS_DIR)
        leftovers = list(hub.glob('models--Wan-AI--*/tokenizer/tokenizer.json'))
        self.assertEqual(leftovers, [])
        index = _vendored.load_tokenizer_index()
        wan_entries = [
            key for key in index
            if key.startswith('models--Wan-AI--') and key.endswith('/tokenizer/tokenizer.json')
        ]
        self.assertGreaterEqual(len(wan_entries), 10)
        self.assertEqual(len({index[key] for key in wan_entries}), 1)

    def test_offline_hunyuan_dit_vocab_txt_is_served(self):
        path = huggingface_hub.hf_hub_download(
            'Tencent-Hunyuan/HunyuanDiT-Diffusers',
            filename='vocab.txt',
            subfolder='tokenizer',
            local_files_only=True,
        )
        self.assertTrue(os.path.isfile(path))
        with open(path, encoding='utf-8') as handle:
            lines = [line for line in handle if line.strip()]
        self.assertGreater(len(lines), 1000)

        packaged = (
            Path(_vendored.HUB_CONFIGS_DIR)
            / 'models--Tencent-Hunyuan--HunyuanDiT-Diffusers'
            / 'tokenizer'
            / 'vocab.txt'
        )
        self.assertFalse(packaged.exists())

    def test_offline_ltx_tokenizer_model_is_served(self):
        path = huggingface_hub.hf_hub_download(
            'Lightricks/LTX-2',
            filename='tokenizer.model',
            subfolder='tokenizer',
            local_files_only=True,
        )
        self.assertTrue(os.path.isfile(path))
        self.assertGreater(os.path.getsize(path), 1024)

        packaged = (
            Path(_vendored.HUB_CONFIGS_DIR)
            / 'models--Lightricks--LTX-2'
            / 'tokenizer'
            / 'tokenizer.model'
        )
        self.assertFalse(packaged.exists())

    def test_hunyuan_dit_vocab_size_matches_materialized_tree(self):
        from transformers import BertTokenizer

        repo_id = 'Tencent-Hunyuan/HunyuanDiT-Diffusers'
        from_repo = BertTokenizer.from_pretrained(
            repo_id, subfolder='tokenizer', local_files_only=True)
        tree = _vendored.materialize_vendored_repo(repo_id)
        from_tree = BertTokenizer.from_pretrained(
            os.path.join(tree, 'tokenizer'), local_files_only=True)

        self.assertGreater(from_repo.vocab_size, 5)
        self.assertEqual(from_repo.vocab_size, from_tree.vocab_size)
        self.assertEqual(len(from_repo), len(from_tree))


if __name__ == '__main__':
    unittest.main()
