import unittest

try:
    import tkinter as tk

    _ROOT = tk.Tk()
    _ROOT.withdraw()
except Exception:
    _ROOT = None


@unittest.skipUnless(_ROOT is not None, 'Tk is not available')
class PreviewEntryTest(unittest.TestCase):
    def setUp(self):
        from dgenerate.console.formentries.previewentry import _PreviewEntry

        self.frame = tk.Frame(_ROOT)
        self.addCleanup(self.frame.destroy)
        self.entry = _PreviewEntry(
            form=object(),
            master=self.frame,
            row=0,
            config={'label': 'Preview', 'arg': '--preview'},
            placeholder='@preview',
        )

    def test_an_unchecked_box_inserts_nothing(self):
        self.assertEqual(self.entry.template('before\n@preview\nafter'), 'before\nafter')

    def test_one_step_inserts_the_bare_flag(self):
        self.entry.bool_var.set(True)
        self.entry.steps_var.set('1')
        self.assertEqual(self.entry.template('@preview'), '--preview')
        self.entry.steps_var.set('')
        self.assertEqual(self.entry.template('@preview'), '--preview')

    def test_a_larger_interval_is_written_out(self):
        self.entry.bool_var.set(True)
        self.entry.steps_var.set('4')
        self.assertEqual(self.entry.template('@preview'), '--preview 4')
        self.assertEqual(str(self.entry.steps_entry.cget('state')), 'normal')

    def test_the_label_names_the_step_interval(self):
        self.assertIn('Every N Steps', self.entry.label_widget.cget('text'))

    def test_the_checkbox_and_spinbox_share_one_row(self):
        self.assertEqual(self.entry.widget_rows, 1)
        self.assertEqual(self.entry.checkbox.master, self.entry.steps_entry.master)

    def test_the_spinbox_stays_disabled_until_the_box_is_checked(self):
        self.assertEqual(str(self.entry.steps_entry.cget('state')), 'disabled')
        self.entry.bool_var.set(True)
        self.assertEqual(str(self.entry.steps_entry.cget('state')), 'normal')
