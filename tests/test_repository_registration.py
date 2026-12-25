"""Protect mandatory model gates when the data workflow adds checks."""
import unittest

from scripts.check_repository import REQUIRED_CHECKS, ROOT, check_default_checks, check_markdown


class CheckRegistrationTests(unittest.TestCase):
    def validate(self, commands):
        errors = []
        passed = check_default_checks(commands, errors)
        return passed, errors

    def test_data_checks_can_extend_economic_gates(self):
        commands = list(REQUIRED_CHECKS) + [
            'python -m unittest discover -s tests -p "test_data_intake.py" -v',
            'python -m py_compile scripts/validate_data_intake.py',
            'python scripts/validate_data_intake.py --help',
        ]
        self.assertEqual(self.validate(commands), (True, []))

    def test_data_checks_cannot_replace_the_solver(self):
        commands = [c for c in REQUIRED_CHECKS if 'solve_stochastic.py' not in c]
        commands.append('python -m py_compile scripts/validate_data_intake.py')
        passed, errors = self.validate(commands)
        self.assertFalse(passed)
        self.assertTrue(any('Required current economic checks' in e for e in errors))

    def test_archived_and_external_checks_are_rejected(self):
        for command in (
            'python archive/2026-11-26_pre_dsge/check.py',
            'python -m unittest discover -s archive -v',
            'python -m py_compile ../foreign.py',
            'python scripts/validate_data_intake.py && python archive/check.py',
        ):
            with self.subTest(command=command):
                passed, errors = self.validate(list(REQUIRED_CHECKS) + [command])
                self.assertFalse(passed)
                self.assertTrue(any('Supplementary check' in e for e in errors))

    def test_duplicate_required_checks_are_rejected(self):
        passed, errors = self.validate(list(REQUIRED_CHECKS) + [REQUIRED_CHECKS[0]])
        self.assertFalse(passed)
        self.assertTrue(any('duplicate' in e for e in errors))


class MarkdownValidationTests(unittest.TestCase):
    def check(self, text):
        errors = []
        links = check_markdown(ROOT / 'README.md', text, errors)
        return links, errors

    def test_ignore_literal_code_and_preserve_real_links(self):
        text = r"""
  ~~~~powershell
  ~~~
  $base [literal](missing.md)
  ~~~~~
```shell
~~~
$out [literal](absent.md)
```
Use `$base` and ``literal ` $var [literal](absent.md)`` with $x$ and \$5.
[Read `model`](model/README.md#scope) and [index](<README.md>).
$$
x = y
$$
"""
        self.assertEqual(self.check(text), (2, []))

    def test_report_unclosed_fence(self):
        _, errors = self.check('~~~~\n~~~\n```')
        self.assertEqual(errors, ['Unclosed code fence: README.md'])

    def test_report_real_math_and_broken_links_after_commands(self):
        text = '~~~powershell\n$dir\n~~~\n`$out` $x\n\n$y [missing](absent.md#section)'
        links, errors = self.check(text)
        self.assertEqual(links, 1)
        self.assertEqual(errors, ['Unpaired inline math: README.md',
                                  'Broken current link: README.md -> absent.md#section'])
        self.assertEqual(self.check('Use `$$` then $$x'), (0, ['Unpaired display math: README.md']))


if __name__ == '__main__':
    unittest.main()
