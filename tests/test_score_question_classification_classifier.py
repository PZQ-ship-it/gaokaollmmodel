import unittest, os, sys, gc, re
from langchain_ollama import ChatOllama
import asyncio

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent.chains.intention_recognition_chain import create_score_question_classification_classifier

# 修改结果提取函数，匹配新的输出格式并根据特征进行分类
def extract_result(response):
    # 使用正则表达式匹配"特征："后面的内容，[过滤中性特征]前的内容
    match_feature = re.search(r"(?<=\[特征提取\]\n特征：)(.*?)(?=\n\n\[过滤中性特征\])", response, re.DOTALL)
    if match_feature:
        features = match_feature.group(1).strip()
    else:
        raise ValueError(f"Cannot extract features from response: {response}")
    match = re.search(r"\[特征提取\]\n特征：(.+?)(?:\n|$)", response, re.DOTALL)
    if match:
        features = match.group(1).strip()
        
        # 检查是否存在1类特征词（可能性动词和小值词）
        has_class1 = "可能性动词" in features or "小值词" in features
        
        # 检查是否存在2类特征词（大值词和统计词）
        has_class2 = "大值词" in features or "统计词" in features
        
        # 根据存在的特征词返回分类
        if has_class1 and has_class2:
            return "3"  # 同时存在1类和2类特征
        elif has_class1:
            return "1"  # 只存在1类特征
        elif has_class2:
            return "2"  # 只存在2类特征
        else:
            # 如果都没有找到相关特征词，抛出异常
            raise ValueError(f"Cannot classify response: no feature words found in '{features}'")
    
    # 如果没有匹配到"特征："部分，抛出异常
    raise ValueError(f"Cannot extract features from response: {response}")

class TestScoreQuestionClassificationClassifier(unittest.TestCase):
    def setUp(self):
        # 使用实际的 LLM 模型
        self.llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)
        self.classifier = create_score_question_classification_classifier(self.llm)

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

    def test_score_question_classification(self):
        # 测试用例：包含不同场景的用户输入
        test_cases = [
            {
                "input": "北大去年的最低录取分数线是多少？",
                "expected_class": "1"  # 查询最低分数线 - 只含小值词 - 类别1
            },
            {
                "input": "我考了650分能上北京大学医学专业吗？",
                "expected_class": "1"  # 询问能否上某校某专业 - 只含可能性动词 - 类别1
            },
            {
                "input": "去年清华计算机专业的最低录取位次是多少？",
                "expected_class": "1"  # 查询最低位次 - 只含小值词 - 类别1
            },
            {
                "input": "上海交大金融专业的录取线是多少？",
                "expected_class": "1"  # 查询录取分数线 - 只含小值词 - 类别1
            },
            {
                "input": "浙江大学物理专业去年的最低分是多少？",
                "expected_class": "1"  # 查询最低分 - 只含小值词 - 类别1
            },
            {
                "input": "我考了680分，能被武汉大学录取吗？",
                "expected_class": "1"  # 询问能否被录取 - 只含可能性动词 - 类别1
            },
            {
                "input": "630分能报考华中科技大学吗？",
                "expected_class": "1"  # 询问能否报考 - 只含可能性动词 - 类别1
            },
            {
                "input": "南方科技大学的历年分数线是多少？",
                "expected_class": "1"  # 查询历年分数线 - 只含小值词 - 类别1
            },
            {
                "input": "北京航空航天大学在广东的录取分数？",
                "expected_class": "1"  # 查询录取分数 - 只含小值词 - 类别1
            },
            {
                "input": "复旦大学医学院在江苏的最低录取位次？",
                "expected_class": "1"  # 查询最低录取位次 - 只含小值词 - 类别1
            },
            {
                "input": "清华大学计算机专业的平均分是多少？",
                "expected_class": "2"  # 查询平均分 - 只含统计词 - 类别2
            },
            {
                "input": "北京大学法学院去年的最高分是多少？",
                "expected_class": "2"  # 查询最高分 - 只含大值词 - 类别2
            },
            {
                "input": "中国人民大学经济学院的平均位次是多少？",
                "expected_class": "2"  # 查询平均位次 - 只含统计词 - 类别2
            },
            {
                "input": "上海交通大学医学院历年的最高位次？",
                "expected_class": "2"  # 查询最高位次 - 只含大值词 - 类别2
            },
            {
                "input": "复旦大学去年录取的平均分数是多少？",
                "expected_class": "2"  # 查询平均分数 - 只含统计词 - 类别2
            },
            {
                "input": "浙江大学计算机学院最高录取分数是多少？",
                "expected_class": "2"  # 查询最高录取分数 - 只含大值词 - 类别2
            },
            {
                "input": "南开大学化学专业的最高录取位次？",
                "expected_class": "2"  # 查询最高录取位次 - 只含大值词 - 类别2
            },
            {
                "input": "哈尔滨工业大学在江苏招生的平均分数？",
                "expected_class": "2"  # 查询平均分数 - 只含统计词 - 类别2
            },
            {
                "input": "西安交通大学计算机专业在广东的平均位次？",
                "expected_class": "2"  # 查询平均位次 - 只含统计词 - 类别2
            },
            {
                "input": "武汉大学文学院录取的最高分是多少？",
                "expected_class": "2"  # 查询最高分 - 只含大值词 - 类别2
            },
            {
                "input": "600分能上平均分580的学校吗？",
                "expected_class": "3"  # 同时包含可能性动词和统计词 - 类别3
            },
            {
                "input": "我700分能上北大吗？北大平均分多少？",
                "expected_class": "3"  # 同时包含可能性动词和统计词 - 类别3
            },
            {
                "input": "请问北京大学招收的学生平均分和最高分是多少？",
                "expected_class": "3"  # 同时包含统计词和大值词 - 类别3
            },
            {
                "input": "中国科学技术大学的分数线和平均分是多少？",
                "expected_class": "3"  # 同时包含小值词和统计词 - 类别3
            },
            {
                "input": "我想知道清华最高分和最低分的差距是多少？",
                "expected_class": "3"  # 同时包含大值词和小值词 - 类别3
            },
            {
                "input": "北京大学的最低分和平均分分别是多少？",
                "expected_class": "3"  # 同时包含小值词和统计词 - 类别3
            },
            {
                "input": "我能考上北大医学院吗？它的最高分是多少？",
                "expected_class": "3"  # 同时包含可能性动词和大值词 - 类别3
            }
        ]
        
        for case in test_cases:
            raw_result = self.classifier.invoke({"user_input": case["input"]})
            try:
                result = extract_result(raw_result)
                self.assertEqual(result, case["expected_class"], 
                               f"Test failed for input: {case['input']}\nExpected class: {case['expected_class']}\nGot: {result}\nRaw response: {raw_result}")
            except ValueError as e:
                self.fail(f"Failed to extract result for input: {case['input']}\nError: {str(e)}\nRaw response: {raw_result}")

if __name__ == '__main__':
    unittest.main()