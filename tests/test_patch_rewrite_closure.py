from pathlib import Path
import unittest

from inference_manager.monkey_patches import load_module

ROOT = Path(__file__).resolve().parents[1] / '.inference-manager/monkey_patches'
rewrite = load_module(ROOT / '_rewrite.py', ROOT).rewrite_function


class RewriteClosureTests(unittest.TestCase):
    def test_constructor_preserves_super_class_cell_and_composes(self):
        class Base:
            def __init__(self, value):
                self.value = value

        class Child(Base):
            def __init__(self, value):
                super().__init__(value + 1)

        original = Child.__init__
        Child.__init__ = rewrite(original, [('value + 1', 'value + 2')], name='test')
        self.assertEqual(Child(10).value, 12)
        Child.__init__ = rewrite(Child.__init__, [('value + 2', 'value + 3')], name='test')
        self.assertEqual(Child(10).value, 13)
        self.assertEqual(Child.__init__.__qualname__, original.__qualname__)

    def test_other_lexical_bindings_are_preserved(self):
        offset = 10

        def answer(value):
            return value + offset

        fixed = rewrite(answer, [('value + offset', 'value + offset + 1')], name='test')
        self.assertEqual(fixed(2), 13)


if __name__ == '__main__':
    unittest.main()
