import unittest

from dgenerate.transpile import ParseError, transpile


class TestTranspileBlocks(unittest.TestCase):

    def test_set_is_not_stepped(self):
        output = transpile('{% set x = 5 %}\n\\print {{ x }}\n', relaxed=True)
        self.assertNotIn('script.step', output)
        self.assertIn('\n5\n', output)
        self.assertIn("script.directive('print', '{{ x }}')", output)

    def test_filter_renders_then_runs(self):
        output = transpile('{% filter upper %}hi{% endfilter %}\n\\print after\n', relaxed=True)
        self.assertNotIn('script.step', output)
        self.assertIn("script.run_rendered(script.filter('upper', 'hi'))", output)
        self.assertIn("script.directive('print', 'after')", output)

    def test_with_renders_then_runs(self):
        output = transpile('{% with x = 1 %}{{ x }}{% endwith %}\n', relaxed=True)
        self.assertNotIn('script.step', output)
        self.assertIn('def _render_1():', output)
        self.assertIn('x = 1', output)
        self.assertIn('script.run_rendered(str(x))', output)

    def test_tuple_for_is_a_python_loop(self):
        source = (
            "{% for a, b in [('x', 1), ('y', 2)] %}\n"
            '\\print {{ a }}={{ b }}\n'
            '{% endfor %}\n'
        )
        output = transpile(source, relaxed=True)
        self.assertNotIn('script.step', output)
        self.assertIn("('x', 1)", output)
        self.assertIn('for _loop0, (a, b) in enumerate(_items0):', output)

    def test_parentheses_still_group(self):
        output = transpile('\\print {{ (1 + 2) }}\n', relaxed=True)
        self.assertIn('(1 + 2)', output)
        self.assertNotIn('(1 + 2,)', output)

    def test_broken_for_is_a_syntax_error(self):
        source = '{% for in in range(0, 100) %}\n\\print {{ i }}\n{% endfor %}\n'
        with self.assertRaises(ParseError) as caught:
            transpile(source, relaxed=True)
        message = str(caught.exception)
        self.assertIn('Template syntax error on line 1', message)
        self.assertNotIn('script.step', message)

    def test_valid_for_still_lowers(self):
        source = '{% for i in range(0, 100) %}\n\\print {{ i }}\n{% endfor %}\n'
        output = transpile(source, relaxed=True)
        self.assertIn('for _loop0, i in enumerate', output)
        self.assertNotIn('script.step', output)

    def test_scanner_syntax_error_stops_translation(self):
        with self.assertRaises(ParseError) as caught:
            transpile('{% raw %}\n\\print inside\n')
        message = str(caught.exception)
        self.assertIn('Template Syntax Error', message)
        self.assertNotIn('BatchProcessError', message)

    def test_uncompiled_tag_still_steps(self):
        output = transpile('{% macro name() %}hi{% endmacro %}\n', relaxed=True)
        self.assertIn('script.step', output)
        self.assertIn('{% macro name() %}', output)

    def test_jinja_is_tests_are_compiled(self):
        none = transpile('{% if x is none %}\n\\print yes\n{% endif %}\n', relaxed=True)
        self.assertIn('is None', none)
        self.assertNotIn("if script.eager('x'):", none)
        truth = transpile('{% if x is true %}\n\\print yes\n{% endif %}\n', relaxed=True)
        self.assertIn('is True', truth)
        inverted = transpile('{% if x is not none %}\n\\print yes\n{% endif %}\n', relaxed=True)
        self.assertIn('not (', inverted)
        self.assertIn('is None', inverted)
        odd = transpile('{% if x is odd %}\n\\print yes\n{% endif %}\n', relaxed=True)
        self.assertIn("script.test('odd'", odd)
        sameas = transpile('{% if x is sameas y %}\n\\print yes\n{% endif %}\n', relaxed=True)
        self.assertIn("script.test('sameas'", sameas)
        self.assertIn('y', sameas)
        divisible = transpile(
            '{% if x is divisibleby(3) %}\n\\print yes\n{% endif %}\n', relaxed=True)
        self.assertIn("script.test('divisibleby'", divisible)
        self.assertIn('3', divisible)
        bare = transpile(
            '{% if x is divisibleby 3 %}\n\\print yes\n{% endif %}\n', relaxed=True)
        self.assertIn("script.test('divisibleby'", bare)
        self.assertIn('3', bare)

    def test_negative_seed_lowers(self):
        output = transpile(
            'stabilityai/sd-turbo --prompts "a cat" --seeds -1\n', relaxed=True)
        self.assertIn('config.seeds = [-1]', output)
        self.assertNotIn('script.step', output)

    def test_fallback_run_argv_keeps_verbose_and_plugins(self):
        output = transpile(
            '{% if flag %}\n'
            '{{ model }} --prompts "{{ prompt }}" --extra-unknown 1 -v --plugin-modules foo.py\n'
            '{% endif %}\n',
            relaxed=True)
        self.assertIn('script.run_argv', output)
