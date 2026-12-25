"""Exercise the navigation and its registry without changing research files."""
import json
import unittest
from unittest.mock import patch

from scripts import research_index as index


class ResearchIndexTests(unittest.TestCase):
    def test_published_catalogue_is_current(self):
        self.assertEqual(index.sync(index.ROOT), [])
        registry = json.loads((index.ROOT / 'project.json').read_text(encoding='utf-8'))
        self.assertEqual(registry['research_index'], index.INDEX)
        paths = registry['current_documents']
        self.assertEqual(len(set(paths)), len(paths))

    def test_numeric_order_and_shared_numbers_do_not_hide_docs(self):
        listed = ['docs/20_z.md', 'docs/20a_next.md', 'docs/100_future.md', 'docs/20_a.md',
                  'docs/03_first.md', 'docs/validation/20_fake.md', 'docs/README.md']
        root = index.ROOT
        with patch.object(index.Path, 'exists', return_value=True), \
             patch.object(index.subprocess, 'check_output', return_value='\0'.join(listed).encode()):
            actual = [p for _, _, p in index.numbered_docs(root)]
        self.assertEqual(actual, [listed[i] for i in (4, 3, 0, 1, 2)])

    def test_only_linked_artifacts_get_shortcuts(self):
        text = '# 12｜Title\n[setup](../scripts/input.json) [code](../scripts/task.py) ' \
               '[report](validation/first.json) [rest](validation/second.json)'
        row = index.item('12', 'docs/12_topic.md', text)
        self.assertIn('[Title](12_topic.md)', row)
        self.assertIn('(../scripts/task.py)', row)
        self.assertIn('(validation/first.json)', row)
        self.assertNotIn('second.json', row)
        self.assertNotIn('tests/', row)

    def test_decisions_are_not_inferred_from_section_numbers(self):
        registry = json.loads((index.ROOT / 'project.json').read_text(encoding='utf-8'))
        registry['current_progress_document'] = 'docs/999_unknown.md'
        with patch.object(index.json, 'loads', return_value=registry):
            with self.assertRaisesRegex(ValueError, 'current_progress_document'):
                index.sync(index.ROOT)


if __name__ == '__main__':
    unittest.main()
