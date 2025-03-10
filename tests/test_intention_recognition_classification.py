import unittest
import os, sys, gc
import asyncio
from langchain_ollama import ChatOllama

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent.chains.intention_recognition_chain import (
    create_intention_recognition_classifier,
    create_detailed_intention_recognition_classifier,
    create_close_question_classification_classifier,
    create_open_question_classification_classifier,
    create_score_question_classification_classifier
)
from src.gaokaollm.agent.chains.score_filter_chain import create_score_filter_generator
import re

class TestIntentionRecognitionClassification(unittest.TestCase):
    def setUp(self):
        # 使用实际的 LLM 模型
        self.llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)
        self.intention_recognition_classifier = create_intention_recognition_classifier(self.llm)
        self.detailed_intention_recognition_classifier = create_detailed_intention_recognition_classifier(self.llm)
        self.close_question_classification_classifier = create_close_question_classification_classifier(self.llm)
        self.open_question_classification_classifier = create_open_question_classification_classifier(self.llm)
        self.score_question_classification_classifier = create_score_question_classification_classifier(self.llm)
        self.score_filter_generator = create_score_filter_generator(self.llm)

    def tearDown(self):
        # 尝试关闭 LLM 的连接，避免 ResourceWarning
        if hasattr(self.llm, "close"):
            try:
                self.llm.close()
            except Exception:
                pass
        elif hasattr(self.llm, "aclose"):
            try:
                asyncio.run(self.llm.aclose())
            except Exception:
                pass
        gc.collect()
    
    def extract_score_result(self, response):
        # 从分数分类结果中提取数字结果
        match = re.search(r"【Result】(\d)", response)
        return match.group(1) if match else None
    
    def run_intention_recognition_flow(self, user_input):
        """
        模拟意图识别节点的完整流程，返回分类结果和其他相关信息
        """
        # 步骤1: 使用基本意图识别分类器
        intention_res = self.intention_recognition_classifier.invoke({"user_input": user_input})
        result = {
            "intention_recognition": "是" if "是" in intention_res else "否",
            "retriever": None,
            "not_support_function": None
        }
        
        if "否" in intention_res:
            result["retriever"] = "不需要检索"
            return result
        
        # 步骤2: 获取学校和专业名称
        filter_result = self.score_filter_generator.invoke({"user_input": user_input})
        major = None
        school = None
        for line in filter_result.split('\n'):
            line = line.strip()
            if line.startswith('专业：'):
                major = line[3:].strip()
                if major == "无":
                    major = None
            elif line.startswith('大学：'):
                school = line[3:].strip()
                if school == "无":
                    school = None
        
        result["major"] = major
        result["school"] = school
        
        # 模拟 EntityManager.major_exists 和 school_exists
        # 在实际测试中，这里可以使用 mock 或者预定义的专业和学校列表
        major_exists = major is not None and major not in ["无", ""]
        school_exists = school is not None and school not in ["无", ""]
        
        result["major_exists"] = major_exists
        result["school_exists"] = school_exists
        
        if major_exists or school_exists:
            close_question_res = self.close_question_classification_classifier.invoke({"user_input": user_input})
            result["close_question_classification"] = close_question_res
            
            if close_question_res == "1":
                # 选科要求
                result["retriever"] = "需要选科要求检索"
            elif close_question_res == "2":
                # 检查是否包含平均和最高
                contains_average = bool(re.search("平均", user_input))
                contains_highest = bool(re.search("最高", user_input))
                result["contains_average"] = contains_average
                result["contains_highest"] = contains_highest
                
                if contains_average or contains_highest:
                    info = []
                    if contains_average:
                        info.append("平均分或平均位次")
                    if contains_highest:
                        info.append("最高分或最高位次")
                    result["not_support_function"] = f"不支持的功能：{'、'.join(info)}"
                
                result["retriever"] = "需要分数线检索"
            elif close_question_res == "3":
                result["retriever"] = "不需要检索"
        else:
            open_question_res = self.open_question_classification_classifier.invoke({"user_input": user_input})
            result["open_question_classification"] = open_question_res
            
            if open_question_res == "1":
                # 模拟 handle_missing_keys 的逻辑
                result["retriever"] = "需要专门检索"  # 假设所有字段都提供了
            elif open_question_res == "2":
                result["retriever"] = "不需要检索"
        
        return result
    
    def test_score_question_classification(self):
        """测试分数线问题分类器"""
        test_cases = [
            {
                "input": "北大去年的最低录取分数线是多少？",
                "expected_class": "1"  # 查询最低分数线 - 小值词 - 类别1
            },
            {
                "input": "清华大学计算机专业的平均分是多少？",
                "expected_class": "2"  # 查询平均分 - 统计词 - 类别2
            },
            {
                "input": "我700分能上北大吗？北大平均分多少？",
                "expected_class": "3"  # 同时包含可能性动词和统计词 - 类别3
            }
        ]
        
        for case in test_cases:
            raw_result = self.score_question_classification_classifier.invoke({"user_input": case["input"]})
            try:
                result = self.extract_score_result(raw_result)
                self.assertEqual(result, case["expected_class"], 
                               f"Test failed for input: {case['input']}\nExpected class: {case['expected_class']}\nGot: {result}\nRaw response: {raw_result}")
            except Exception as e:
                self.fail(f"Failed to extract result for input: {case['input']}\nError: {str(e)}\nRaw response: {raw_result}")
    
    def test_intention_recognition_flow(self):
        """测试完整的意图识别流程"""
        test_cases = [
            {
                "input": "今天天气怎么样？",
                "expected": {
                    "intention_recognition": "否",
                    "retriever": "不需要检索"
                }
            },
            {
                "input": "北大去年的最低录取分数线是多少？",
                "expected": {
                    "intention_recognition": "是",
                    "retriever": "需要分数线检索"
                }
            },
            {
                "input": "清华大学计算机专业的平均分是多少？",
                "expected": {
                    "intention_recognition": "是",
                    "retriever": "需要分数线检索",
                    "not_support_function": "不支持的功能：平均分或平均位次"
                }
            },
            {
                "input": "上海交大最高分是多少？",
                "expected": {
                    "intention_recognition": "是",
                    "retriever": "需要分数线检索",
                    "not_support_function": "不支持的功能：最高分或最高位次"
                }
            },
            {
                "input": "报考北大人工智能专业需要什么科目？",
                "expected": {
                    "intention_recognition": "是",
                    "retriever": "需要选科要求检索"
                }
            }
        ]
        
        for case in test_cases:
            result = self.run_intention_recognition_flow(case["input"])
            
            # 检查关键字段是否符合预期
            for key, expected_value in case["expected"].items():
                self.assertEqual(result.get(key), expected_value, 
                               f"Test failed for input: {case['input']}\nField: {key}\nExpected: {expected_value}\nGot: {result.get(key)}")

if __name__ == '__main__':
    unittest.main()