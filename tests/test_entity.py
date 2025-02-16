import unittest, os, sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent.rag.mixrag.entity import EntityManager

class TestEntityManager(unittest.TestCase):
    def setUp(self):
        self.entity_manager = EntityManager()
        self.entity_manager.init_system()

    def test_school_exists(self):
        self.assertTrue(self.entity_manager.school_exists("清华大学"))
        self.assertFalse(self.entity_manager.school_exists("不存在的学校"))

    def test_major_exists(self):
        self.assertTrue(self.entity_manager.major_exists("计算机科学与技术"))
        self.assertFalse(self.entity_manager.major_exists("不存在的专业"))

if __name__ == '__main__':
    unittest.main()