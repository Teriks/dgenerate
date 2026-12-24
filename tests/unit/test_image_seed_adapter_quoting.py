import unittest

import dgenerate.mediainput as _mi

URL = 'https://url.com?arg=hello+world'
IMAGE = 'examples/media/earth.jpg'


class ImageSeedAdapterQuotingTests(unittest.TestCase):

    def _groups(self, uri):
        return [[image.path for image in group]
                for group in _mi.parse_image_seed_uri(uri).adapter_images]

    def test_quoted_plus_symbol(self):
        for uri in (f"adapter: '{URL}' + {IMAGE}",
                    f'adapter:"{URL}" + {IMAGE}',
                    f"{IMAGE};adapter='{URL}' + {IMAGE}",
                    f'{IMAGE};adapter="{URL}" + {IMAGE}',
                    f'adapter: "{URL}" + {IMAGE};control={IMAGE}'):
            with self.subTest(uri=uri):
                self.assertEqual(self._groups(uri), [[URL, IMAGE]])

    def test_quoted_comma_and_pipe(self):
        for prefix in ('adapter: ', f'{IMAGE};adapter='):
            with self.subTest(prefix=prefix):
                self.assertEqual(
                    self._groups(f'{prefix}"{URL},b|c"|resize=64 + {IMAGE}, {IMAGE}'),
                    [[f'{URL},b|c', IMAGE], [IMAGE]])

    def test_arguments_beside_and_inside_quotes(self):
        for prefix in ('adapter: ', f'{IMAGE};adapter='):
            for image in (f'"{IMAGE}"|resize=64|aspect=False|align=8',
                          f'"{IMAGE}|resize=64|aspect=False|align=8"',
                          f'"{IMAGE}"|resize="64"|aspect="False"|align="8"'):
                with self.subTest(prefix=prefix, image=image):
                    parsed = _mi.parse_image_seed_uri(prefix + image).adapter_images[0][0]
                    self.assertEqual(
                        (parsed.path, parsed.resize, parsed.aspect, parsed.align),
                        (IMAGE, (64, 64), False, 8))

    def test_syntax_errors_are_image_seed_errors(self):
        for prefix in ('adapter: ', f'{IMAGE};adapter='):
            for value in (f'{IMAGE}, ', f'{IMAGE}|unknown=1', f'{IMAGE} + "{IMAGE}'):
                with self.subTest(prefix=prefix, value=value):
                    with self.assertRaises(_mi.ImageSeedParseError):
                        _mi.parse_image_seed_uri(prefix + value)

    def test_missing_images(self):
        with self.assertRaisesRegex(_mi.ImageSeedParseError, 'at least one file|Missing adapter'):
            _mi.parse_image_seed_uri('adapter:')


if __name__ == '__main__':
    unittest.main()
