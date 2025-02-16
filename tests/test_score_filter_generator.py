import unittest, os, sys, gc
from langchain_ollama import ChatOllama
import asyncio

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent.chains.score_filter_chain import create_score_filter_generator

class TestScoreFilterGenerator(unittest.TestCase):
    def setUp(self):
        # 使用实际的 LLM 模型
        self.llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)
        self.generator = create_score_filter_generator(self.llm)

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

    def test_score_filter(self):
        # 测试用例：包含不同场景的用户输入
        test_cases = [
            {
                "input": "我考了600分，录取省份是浙江，选科是物理、化学，请给我推荐一些合适的学校和专业。",
                "expected_university": "无"
            },
            {
                "input": "我考了650分，录取省份是河北，选科是物理、化学、生物，想报考医学专业，可以报哪些学校？",
                "expected_university": "无"
            },
            {
                "input": "我想报考浙江大学计算机专业，我考了680分，选科是物理、化学，省份是江苏",
                "expected_university": "浙江大学"
            },
            {
                "input": "我打算报考北大医学专业，考了700分，选科是物理、化学，省份是北京",
                "expected_university": "北京大学"
            },
            {
                "input": "我考了720分，选了物理、化学、数学，想报考清华大学计算机专业，录取省份是广东",
                "expected_university": "清华大学"
            },
            {
                "input": "我报考了复旦大学的法学专业，成绩是670分，选科是物理和化学，省份是上海",
                "expected_university": "复旦大学"
            },
            {
                "input": "我想报考南方科技大学的生物专业，成绩是660分，选科是物理、化学、生物，省份是广东",
                "expected_university": "南方科技大学"
            },
            {
                "input": "我考了580分，省份是山东，选了物理、化学，打算报考华东师范大学的化学专业",
                "expected_university": "华东师范大学"
            },
            {
                "input": "我考了690分，想报考南京大学的数学专业，选科是物理、化学，省份是江苏",
                "expected_university": "南京大学"
            },
            {
                "input": "我考了750分，录取省份是浙江，想报考浙大的计算机专业，选科是物理、化学",
                "expected_university": "浙江大学"
            },
            {
                "input": "我打算报考中科大的物理专业，成绩是710分，选科是物理和化学，省份是安徽",
                "expected_university": "中国科学技术大学"
            },
            {
                "input": "我考了660分，想报考华南理工的计算机专业，选科是物理、化学，省份是广东",
                "expected_university": "华南理工大学"
            },
            {
                "input": "我想报考人大社会学专业，成绩是690分，选科是物理和化学，省份是北京",
                "expected_university": "中国人民大学"
            },
            {
                "input": "我考了680分，想报考北航的航空航天专业，选科是物理、化学，省份是北京",
                "expected_university": "北京航空航天大学"
            },
            {
                "input": "我考了700分，选了物理、化学、数学，打算报考上交的电气专业，省份是上海",
                "expected_university": "上海交通大学"
            },
            {
                "input": "我想报考东南大学土木工程专业，成绩是650分，选科是物理、化学，省份是江苏",
                "expected_university": "东南大学"
            },
            {
                "input": "我考了730分，选科是物理、化学，想报考华中科技大学的电子信息专业，省份是湖北",
                "expected_university": "华中科技大学"
            },
            {
                "input": "我考了670分，打算报考南开的金融专业，选科是物理、化学，省份是天津",
                "expected_university": "南开大学"
            },
            {
                "input": "我想报考中山大学的生物医药专业，成绩是690分，选科是物理、化学，省份是广东",
                "expected_university": "中山大学"
            },
            {
                "input": "我考了740分，打算报考浙大的数据科学专业，选科是物理、化学，省份是浙江",
                "expected_university": "浙江大学"
            },
            {
                "input": "我考了620分，选科是物理、化学，想报考厦大的建筑专业，省份是福建",
                "expected_university": "厦门大学"
            },
            {
                "input": "我考了710分，想报考华东理工的化学工程专业，省份是上海，选科是物理、化学",
                "expected_university": "华东理工大学"
            },
            {
                "input": "我考了690分，打算报考西交大的交通工程专业，选科是物理、化学，省份是陕西",
                "expected_university": "西安交通大学"
            },
            {
                "input": "我考了760分，想报考同济的土木工程专业，选科是物理、化学，省份是上海",
                "expected_university": "同济大学"
            },
            {
                "input": "我考了650分，选科是物理、化学，想报考天津大学的计算机专业，省份是天津",
                "expected_university": "天津大学"
            },
            {
                "input": "我考了700分，选了物理、化学，想报考北理工的机械工程专业，省份是北京",
                "expected_university": "北京理工大学"
            },
            {
                "input": "我考了670分，选科是物理、化学，想报考华东师大的英语专业，省份是上海",
                "expected_university": "华东师范大学"
            },
            {
                "input": "我考了730分，打算报考华南师大的心理学专业，选科是物理、化学，省份是广东",
                "expected_university": "华南师范大学"
            },
            {
                "input": "我考了690分，选科是物理、化学，想报考北京科技大学的材料专业，省份是北京",
                "expected_university": "北京科技大学"
            },
            {
                "input": "我考了680分，想报考宁波大学的电子科学与技术专业，省份是浙江，选科是物理、化学",
                "expected_university": "宁波大学"
            },
            {
                "input": "我想报考西南交通大学的铁路运输专业，成绩是710分，选科是物理、化学，省份是四川",
                "expected_university": "西南交通大学"
            },
            {
                "input": "我考了640分，选科是物理、化学，打算报考北邮的通信专业，省份是北京",
                "expected_university": "北京邮电大学"
            },
            {
                "input": "我考了720分，选科是物理、化学，想报考哈工大的航空航天专业，省份是江苏",
                "expected_university": "哈尔滨工业大学"
            },
            {
                "input": "我考了670分，选科是物理、化学，想报考南航的航空航天专业，省份是江苏",
                "expected_university": "南京航空航天大学"
            },
            {
                "input": "我考了700分，选科是物理、化学，想报考哈工程的航空航天专业，省份是陕西",
                "expected_university": "哈尔滨工程大学"
            }
        ]
        
        for case in test_cases:
            result = self.generator.invoke({"user_input": case["input"]})
            university = result.split('\n')[0].split('：')[1]
            self.assertEqual(university, case["expected_university"], 
                           f"Test failed for input: {case['input']}\nExpected university: {case['expected_university']}\nGot: {university}")

if __name__ == '__main__':
    unittest.main()