import unittest, os, sys, gc
from langchain_ollama import ChatOllama
import asyncio

# 获取当前文件的绝对路径，然后找到它的父级目录（即项目根目录）
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.agent.chains.intention_recognition_chain import create_gaokao_question_classification_classifier

class TestGaokaoQuestionClassificationClassifier(unittest.TestCase):
    def setUp(self):
        # 使用实际的 LLM 模型
        self.llm = ChatOllama(model="qwen2.5:7b", temperature=0.0)
        self.classifier = create_gaokao_question_classification_classifier(self.llm)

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

    def test_classification_志愿填报(self):
        # 测试多个志愿填报问题
        inputs = [
            "我录取省份是浙江，选科是物理、化学、生物，我想报计算机专业，请给予志愿填报建议",
            "请问如何填报志愿？",
            "如何选择大学专业？",
            # 测试样例 1：基于分数和选科提供选校建议（添加省份信息）
            "我考了595分，录取省份是浙江，选科是物理、化学，请给我推荐一些合适的学校和专业。",
            "我的分数是600分，选科是理化生，录取省份是上海，能推荐一些适合的学校和专业吗？",
            
            # 测试样例 3：分数较低时的志愿推荐（缺少考生信息）
            "我考了400分，选了历史和政治，能帮我推荐一下可以报考的学校吗？",
            "我考了450分，选科是文科，请帮我推荐一些适合的大学和专业。",
            
            # 测试样例 4：分数较高时的志愿推荐（添加省份信息）
            "我考了650分，录取省份是河北，选科是物理、化学、生物，想报考医学专业，可以报哪些学校？",
            "我的分数是670分，录取省份是上海，选科是理科，能给我推荐一些好的大学和专业吗？",
            
            # 测试样例 5：没有明确学校偏好的情况下，提供志愿推荐（缺少考生信息）
            "我考了580分，录取省份是江苏，选科是物理、化学，请给我推荐合适的学校和专业。",
            "我考了590分，选科是物理、化学，能推荐一些合适的专业吗？",
            
            # 测试样例 6：科目不一致时的推荐（缺少省份信息）
            "我选了物理、化学和生物，考了600分，能推荐我报考哪些专业？",
            "我考了540分，选科是技术、地理，能帮我推荐一些师范类学校和专业吗？",
            
            # 测试样例 7：询问报考热门专业的建议（缺少省份信息）
            "我考了600分，想报考金融专业，能推荐一下可以报考的学校吗？",
            "我想报考计算机专业，考了550分，能推荐一些适合的学校吗？",
            
            # 测试样例 8：询问冷门专业的志愿推荐（缺少考生信息）
            "我考了580分，想报考图书馆学专业，能给我推荐哪些学校吗？",
            "我考了560分，选科是历史、地理，想报考考古学专业，能推荐学校吗？",
            
            # 测试样例 9：查询专业选择与兴趣的匹配建议（添加省份信息）
            "我对人工智能感兴趣，考了600分，录取省份是浙江，能给我推荐相关的专业和学校吗？",
            "我想学习环境科学，考了580分，录取省份是江苏，能推荐一下合适的学校吗？",
            
            # 测试样例 10：综合分数和兴趣给出推荐（缺少考生信息）
            "我考了570分，选科是物理、化学，对材料科学感兴趣，能帮我推荐学校和专业吗？",
            "我得了590分，选科是物理、化学，想学习数据科学，能推荐哪些学校吗？",
            "我选了物理、化学，能报考哪些理工类专业？",
            "我选了物理、化学、生物，能报考哪些医学类专业？",
            "我考了450分，选了历史和地理，能报考哪些学校的专业？",
            "我考了480分，选了物理、化学，能报考哪些学校的工科类专业？",
            "我选了物理、化学，能报考哪些学校的环境科学专业？",
            "我选了物理、化学、生物，能报考哪些学校的生命科学专业？",
            "我选了技术、地理，能报考哪些师范类学校和专业？",
            "我选了政治、历史，能报考哪些学校的文学类专业？",
            
            # 测试样例 12：补充选科后查询
            "我考了570分，选科是物理、化学、历史，能报考哪些学校的社会科学专业？",
            "我考了600分，选科是物理、化学、地理，能报考哪些学校的环境专业？"
        ]
        for user_input in inputs:
            result = self.classifier.invoke({"user_input": user_input})
            self.assertEqual(result, "1", f"Failed for input: {user_input}")

    def test_classification_选科要求(self):
        # 测试多个选科要求问题
        inputs = [
            "报考电子信息专业需要什么科目？",
            "某大学选科需要学哪些科目？",
           
            # 测试样例 1：查询浙江大学计算机专业的选科要求
            "浙江大学计算机专业的选科要求是什么？",
            "报考浙江大学计算机专业需要选哪些科目？",
            
            # 测试样例 2：清华大学的选科要求
            "清华大学计算机专业的选科要求是什么？",
            "想报考清华大学，计算机专业的选科要求是什么？",
            
            # 测试样例 3：复旦大学的选科要求
            "复旦大学金融专业的选科要求是什么？",
            "报考复旦大学的金融专业需要选哪些科目？",
            
            # 测试样例 4：上海地区的选科要求
            "上海市的上海交通大学计算机专业的选科要求是什么？",
            "上海市的复旦大学医学院的选科要求是什么？",
            
            # 测试样例 5：某学校具体选科要求（文科类）
            "报考北京大学文科专业的选科要求是什么？",
            "我想报考北京大学的法学专业，选科要求是什么？",
            
            # 测试样例 6：医学类专业的选科要求
            "报考医学类专业的选科要求是什么？",
            "我想报考临床医学专业，选科要求有哪些？",
            
            # 测试样例 8：缺少选科信息，询问是否可以报考
            
            "我选了历史、政治，能报考法律专业吗？"
        
            # 测试样例 10：选科要求与志愿匹配
            
            
            # 测试样例 11：特殊选科情况的专业推荐
            
        ]
        for user_input in inputs:
            result = self.classifier.invoke({"user_input": user_input})
            self.assertEqual(result, "2", f"Failed for input: {user_input}")

    def test_classification_分数线与不支持(self):
        # 测试多个分数线问题
        inputs = [
            "我考了550分，录取省份是江苏，能报考浙江大学的计算机专业吗？",
            "我梦想报考清华大学，录取省份是北京，能帮我看看分数够不够，是否可以报考呢？",
            "去年北大的分数线是多少？",
            
            "我考了600分，能上清华吗？",
            # 测试样例 1：浙江大学计算机专业的最低分数线
            "浙江大学计算机专业的最低分是多少？",
            "浙江大学计算机专业的录取分数线是多少？",
            
            # 测试样例 2：清华大学的分数线
            "清华大学2024年最低录取分数线是多少？",
            "我想报考清华大学，最低分数是多少？",
            
            # 测试样例 3：复旦大学的分数线
            "复旦大学2024年计算机专业的最低录取分数线是多少？",
            "复旦大学2024年最低分是多少？",
            
            # 测试样例 4：上海地区的分数线查询
            "上海市浙江大学计算机专业的最低分是多少？",
            "上海市2023年清华大学临床医学类的最低录取分数线是多少？",
            
            # 测试样例 5：某个具体年份的分数线
            "2023年浙江大学计算机专业的最低分是多少？",#wrong
            "2023年清华大学化学类的最低分数是多少？",
            "我考了600分，能报考清华大学计算机专业吗？",
            
            # 测试样例 6：查询特定学校某个专业的分数线
            "清华大学临床医学类2022年的录取最低分是多少？",
            "复旦大学金融专业2023年的录取最低分是多少？",
            
            # 测试样例 7：查询某省份学校的分数线
            "河北省清华大学的最低分数线是多少？",
            "江苏省复旦大学的计算机专业分数线是多少？",
            
            # 测试样例 8：某个具体科目或选科组合的分数线
            "我选了物理、化学，2023年浙江大学的录取分数线是多少？",
            "选科为物理、化学、计算机的浙江大学2024年分数线是多少？",
            
            # 测试样例 9：低分查询
            "我得了500分，能报考浙江大学吗？最低分是多少？",
            "我考了480分，能报考清华大学吗？",
            
            # 测试样例 10：高分查询
            "我考了650分，能报考复旦大学吗？最低分是多少？",
            "我得了670分，能报考清华大学吗？最低分是多少？",
            "某校的最高分是多少？",
            "平均分是多少？"
        ]
        for user_input in inputs:
            result = self.classifier.invoke({"user_input": user_input})
            self.assertEqual(result, "3", f"Failed for input: {user_input}")

    # def test_classification_不支持的功能(self):
    #     # 测试多个不支持功能的问题（例如最高分、平均分等）
    #     inputs = [
    #         "某校的最高分是多少？",
    #         "平均分是多少？"
    #     ]
    #     for user_input in inputs:
    #         result = self.classifier.invoke({"user_input": user_input})
    #         self.assertEqual(result, "4", f"Failed for input: {user_input}")

    def test_classification_其他问题(self):
        # 测试多个其他类别的问题
        inputs = [
            "高考难吗？",
            "考试压力大吗？",
            "请问985高校的最低录取分数是多少？"
        ]
        for user_input in inputs:
            result = self.classifier.invoke({"user_input": user_input})
            self.assertEqual(result, "4", f"Failed for input: {user_input}")

if __name__ == '__main__':
    unittest.main()