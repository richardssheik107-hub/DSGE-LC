"""Protect mandatory model gates when the data workflow adds checks."""
import unittest

from scripts.check_repository import REQUIRED_CHECKS, check_default_checks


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


if __name__ == '__main__':
    unittest.main()
