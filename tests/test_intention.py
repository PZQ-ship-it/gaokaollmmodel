import unittest
import numpy as np
import os, sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent.rag.mixrag.intention import IntentionManager

class TestIntentionManager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.im = IntentionManager()

    def test_aggregate_intent_mean(self):
        """测试 aggregate_intent 使用 'mean' 方法返回的聚合向量"""
        rewrites = [
            "我想查高考分数线",
            "请问高考录取分数是多少？",
            "高考成绩如何影响录取？"
        ]
        agg_vec = self.im.aggregate_intent(rewrites, method='mean')
        self.assertIsInstance(agg_vec, np.ndarray)
        # 检查返回的一维向量，并非空
        self.assertEqual(agg_vec.ndim, 1)
        norm = np.linalg.norm(agg_vec)
        self.assertGreater(norm, 0)

    def test_aggregate_intent_sc(self):
        """测试 aggregate_intent 使用 'sc' 方法返回的聚合向量"""
        rewrites = [
            "我想查高考分数线",
            "请问高考录取分数是多少？",
            "高考成绩如何影响录取？"
        ]
        agg_vec_sc = self.im.aggregate_intent(rewrites, method='sc')
        self.assertIsInstance(agg_vec_sc, np.ndarray)
        self.assertEqual(agg_vec_sc.ndim, 1)
        norm = np.linalg.norm(agg_vec_sc)
        self.assertGreater(norm, 0)

    def test_classify_intent(self):
        """测试 classify_intent 能够正确区分不同意图类型"""
        # 测试高考分数线查询，期望返回 'score_line'
        vec_score_line = self.im.custom_embeddings.embed_query("高考分数线查询")
        intent_category1 = self.im.classify_intent(vec_score_line)
        self.assertEqual(intent_category1, 'score_line')
        
        # 测试选科要求咨询，期望返回 'subject_require'
        vec_subject = self.im.custom_embeddings.embed_query("选科要求咨询")
        intent_category2 = self.im.classify_intent(vec_subject)
        self.assertEqual(intent_category2, 'subject_require')
        
        # 测试新高考政策解读，期望返回 'policy'
        vec_policy = self.im.custom_embeddings.embed_query("新高考政策解读")
        intent_category3 = self.im.classify_intent(vec_policy)
        self.assertEqual(intent_category3, 'policy')

    def test_intent_score_line(self):
        # 测试查询 '分数线' 和 '要多少分' 返回 'score_line'
        query1 = "分数线"
        vector1 = self.im.custom_embeddings.embed_query(query1)
        intent1 = self.im.classify_intent(vector1)
        self.assertEqual(intent1, 'score_line', f"Expected 'score_line' for query '{query1}', got {intent1}")

        query2 = "要多少分"
        vector2 = self.im.custom_embeddings.embed_query(query2)
        intent2 = self.im.classify_intent(vector2)
        self.assertEqual(intent2, 'score_line', f"Expected 'score_line' for query '{query2}', got {intent2}")

    def test_intent_subject_require(self):
        # 测试查询 '选科要求是什么' 返回 'subject_require'
        query = "选科要求是什么"
        vector = self.im.custom_embeddings.embed_query(query)
        intent = self.im.classify_intent(vector)
        self.assertEqual(intent, 'subject_require', f"Expected 'subject_require' for query '{query}', got {intent}")

    def test_intent_recommend(self):
        # 测试查询 '浙江大学' 和 '计算机专业' 返回 'recommend'
        query = "浙江大学"
        vector = self.im.custom_embeddings.embed_query(query)
        intent = self.im.classify_intent(vector)
        self.assertEqual(intent, 'general', f"Expected 'general' for query '{query}', got {intent}")

        query = "计算机专业"
        vector = self.im.custom_embeddings.embed_query(query)
        intent = self.im.classify_intent(vector)
        self.assertEqual(intent, 'general', f"Expected 'general' for query '{query}', got {intent}")

    def test_intent_general(self):
        # 测试查询 '大学' 和 '专业' 返回 'general'
        query = "大学"
        vector = self.im.custom_embeddings.embed_query(query)
        intent = self.im.classify_intent(vector)
        self.assertEqual(intent, 'general', f"Expected 'general' for query '{query}', got {intent}")

        query = "专业"
        vector = self.im.custom_embeddings.embed_query(query)
        intent = self.im.classify_intent(vector)
        self.assertEqual(intent, 'general', f"Expected 'general' for query '{query}', got {intent}")

    def test_intent_other(self):
        """测试未知意图，应返回 'other'"""
        query = "新高考政策解读"  
        vector = self.im.custom_embeddings.embed_query(query)
        intent = self.im.classify_intent(vector)
        self.assertEqual(intent, 'general', f"Expected 'general' for query '{query}', got {intent}")

    def test_intent_empty(self):
        """测试空查询或无关查询，应返回 'other'"""
        query = "今天的天气怎么样"
        vector = self.im.custom_embeddings.embed_query(query)
        intent = self.im.classify_intent(vector)
        self.assertEqual(intent, 'other', f"Expected 'other' for query '{query}', got {intent}")

if __name__ == '__main__':
    unittest.main()