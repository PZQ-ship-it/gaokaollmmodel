import sys
import os
import time
import asyncio
from datetime import datetime
import argparse

# 获取项目根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.utils.llm_wrapper import model_manager, global_timer
from src.gaokaollm.agent.config.settings import OPENAI_API_BASE, OPENAI_API_KEY, MODEL_NAME
from langchain_core.messages import HumanMessage
from src.gaokaollm.utils.timer import time_this, time_block

# 导入所有分类器创建函数
from src.gaokaollm.agent.chains.intention_recognition_chain import (
    create_intention_recognition_classifier,
    create_detailed_intention_recognition_classifier,
    create_detailed_intention_recognition_missing_score_classifier,
    create_detailed_intention_recognition_missing_province_classifier, 
    create_detailed_intention_recognition_missing_electives_classifier,
    create_gaokao_question_classification_classifier,
    create_ask_for_info_classifier,
    create_close_question_classification_classifier,
    create_open_question_classification_classifier,
    create_score_question_classification_classifier,
    create_close_question_detail_classification_classifier
)
from src.gaokaollm.agent.chains.filter_chain import create_filter_generator
from src.gaokaollm.agent.chains.university_score_chain import create_university_score_classifier
from src.gaokaollm.agent.chains.subject_requirement_chain import create_subject_requirement_classifier
from src.gaokaollm.agent.chains.rewrite_chain import (
    create_rewrite_generator,
    create_aggregation_generator,
    create_intercept_generator,
    create_summary_generator
)

# 测试用例
test_inputs = [

"我考了595分，录取省份是上海，选科有物理和化学，请给出志愿填报建议",
"浙江大学计算机专业的选科要求是什么？",
"上海市浙江大学计算机专业的最低分是多少？",
"我想报考清华大学",

"我考了595分，录取省份是上海，是否可以填报复旦大学",
"请给出志愿填报建议",
"我考了595分",
"录取省份是上海",
"选科有物理和化学",

"我的成绩是600分，高考省份是浙江，选科有物理和化学，请给出志愿填报建议",
"上海市清华大学的临床医学类的最高位次是多少？",


"我得了500分，高考省份是浙江，选科有技术、地理，梦想学校是浙江大学，能帮我看看怎么填报吗",


"我得了500分，我录取省份是上海，选了历史、政治、地理，能帮我看看怎么填报吗",
"长城大学计算机专业2010年录取分数线是多少",


"我的高考分数是650分，录取省份是河北，选了物理、化学、生物，请提供志愿建议",


"我考了550分，高考省份是浙江，选科有技术、地理，对师范类专业感兴趣，能帮我看看怎么填报吗",


"我的分数是600分，录取省份是上海，能给一些志愿填报的建议吗",


"我得了400分，录取省份是河北，选科是政治和地理，请给予志愿填报建议",
"我考了595分，我来自浙江省，我选了理化生，请给予志愿填报建议",
"我想报考清华大学，666分够么",
"请为我推荐高考志愿",
"我考了558分，录取省份是江苏，能报考浙江大学的计算机专业吗?",
"请问985高校的最低录取分数是多少?",
"我选了物理、化学，能报考哪些理工类专业?",

"我想报计算机专业，请给予志愿填报建议",
"我考了180分，来自浙江省，选科理化生，想报计算机专业",
"北京大学的最低分和平均分分别是多少？",
"北京大学的最低分是多少？",
"北京大学的平均分是多少？",
"我选了物理、化学、生物，我能报考计算机专业吗?",
"我考了600分，录取省份是浙江，选科是历史、地理、政治，我想报计算机专业，偏好杭州和上海的学校，请给予志愿填报建议",
"我来自河北，考了500分，选了历史政治生物，想读金融专业，请为我推荐志愿",
"浙江大学",
"计算机专业",
"分数线",
"要多少分",
"大学",
"专业",
"选科要求是什么",
"我来自河北，考了800分，选了历史政治生物，想读金融专业，请为我推荐志愿"
"我来自河北，考了700分，选了历史科学生物，想读金融专业，请为我推荐志愿",
"我来自河北，考了700分，选了历史物理生物，想读金融专业，请为我推荐志愿",
"我来自河北，考了700分，选了历史技术生物，想读金融专业，请为我推荐志愿",
"我来自浙江，考了700分，选了历史技术地理，想读金融专业，请为我推荐志愿",
"我来自浙江，考了700分，选了历史地理，想读金融专业，请为我推荐志愿",
"我来自浙江，考了100分，选了历史地理，想读金融专业，请为我推荐志愿",
"我来自浙江，考了200分，选了历史地理，想读金融专业，请为我推荐志愿"
"我来自浙江，考了300分，选了历史地理，想读金融专业，请为我推荐志愿",
"我来自浙江，考了400分，选了历史地理，想读金融专业，请为我推荐志愿",
"我来自浙江，考了500分，选了历史地理，想读金融专业，请为我推荐志愿",
"浙江大学",
"计算机专业",
"我录取省份是浙江，选科是物理、化学、生物，我想报计算机专业，请给予志愿填报建议"
]

async def test_classifiers(models_to_test=None, save_report=True):
    """
    测试各种分类器在不同模型下的性能
    
    参数:
        models_to_test: 要测试的模型列表 ['qwen', 'api', 'deepseek', 'all']
        save_report: 是否保存报告到文件
    """
    
    # 初始化数据
    print("初始化模型...")
    
    # 添加本地模型
    model_manager.add_ollama_model("qwen", "qwen2.5:7b", temperature=0.0)
    
    # 仅当有API配置时才添加
    if OPENAI_API_BASE and OPENAI_API_KEY and MODEL_NAME:
        model_manager.add_openai_model(
            "qwen-api", MODEL_NAME, 
            OPENAI_API_BASE, OPENAI_API_KEY, 
            temperature=0.01
        )
    
    # 可选：添加deepseek模型
    try:
        model_manager.add_ollama_model("deepseek", "deepseek-r1:14b", temperature=0.0)
    except Exception as e:
        print(f"无法加载deepseek模型: {e}")
    
    # 确定要测试的模型
    if not models_to_test or 'all' in models_to_test:
        models_to_test = ['qwen']
        if model_manager.get_model("qwen-api"):
            models_to_test.append('api')
        if model_manager.get_model("deepseek"):
            models_to_test.append('deepseek')
    
    # 测试每一种模型
    for model_name in models_to_test:
        print(f"\n===== 测试模型 {model_name} 的分类器 =====")
        
        # 获取模型实例
        if model_name == 'qwen':
            llm = model_manager.get_model("qwen").llm
        elif model_name == 'api':
            llm = model_manager.get_model("qwen-api").llm
        elif model_name == 'deepseek':
            llm = model_manager.get_model("deepseek").llm
        else:
            print(f"未知模型: {model_name}")
            continue
        
        # 重置计时器
        global_timer.reset()
        
        # 创建所有分类器
        print("正在创建分类器...")
        
        # 1. 意图识别相关分类器
        with time_block(f"{model_name}_create_intention_classifiers"):
            intention_classifier = create_intention_recognition_classifier(llm)
            detailed_classifier = create_detailed_intention_recognition_classifier(llm)
            score_classifier = create_detailed_intention_recognition_missing_score_classifier(llm)
            province_classifier = create_detailed_intention_recognition_missing_province_classifier(llm)
            electives_classifier = create_detailed_intention_recognition_missing_electives_classifier(llm)
            gaokao_question_classifier = create_gaokao_question_classification_classifier(llm)
            ask_for_info_classifier = create_ask_for_info_classifier(llm)
            close_question_classifier = create_close_question_classification_classifier(llm)
            open_question_classifier = create_open_question_classification_classifier(llm)
            score_question_classifier = create_score_question_classification_classifier(llm)
            close_detail_classifier = create_close_question_detail_classification_classifier(llm)
        
        # 2. 其他生成器和分类器
        with time_block(f"{model_name}_create_other_generators"):
            filter_generator = create_filter_generator(llm)
            university_score_classifier = create_university_score_classifier(llm)
            subject_requirement_classifier = create_subject_requirement_classifier(llm)
            rewrite_generator = create_rewrite_generator(llm)
            intercept_generator = create_intercept_generator(llm)
            summary_generator = create_summary_generator(llm)
            aggregation_generator = create_aggregation_generator(llm)
        
        # 将所有分类器放入字典，方便测试
        classifiers = {
            # 意图识别相关
            "intention_classifier": intention_classifier,
            "detailed_classifier": detailed_classifier,
            "score_classifier": score_classifier,
            "province_classifier": province_classifier,
            "electives_classifier": electives_classifier,
            "gaokao_question_classifier": gaokao_question_classifier,
            "ask_for_info_classifier": ask_for_info_classifier,
            "close_question_classifier": close_question_classifier,
            "open_question_classifier": open_question_classifier,
            "score_question_classifier": score_question_classifier,
            "close_detail_classifier": close_detail_classifier,
            
            # 其他生成器
            "filter_generator": filter_generator,
            "university_score_classifier": university_score_classifier,
            "subject_requirement_classifier": subject_requirement_classifier,
            "rewrite_generator": rewrite_generator,
            "intercept_generator": intercept_generator,
            "summary_generator": summary_generator,
            "aggregation_generator": aggregation_generator,
        }
        
        # 测试每一个分类器在每个输入上的性能
        for input_idx, test_input in enumerate(test_inputs):
            print(f"\n测试输入 {input_idx+1}/{len(test_inputs)}: {test_input[:30]}...")
            
            # 对每个分类器进行测试
            for name, classifier in classifiers.items():
                with time_block(f"{model_name}_{name}_input{input_idx+1}"):
                    try:
                        result = await classifier.ainvoke({"user_input": test_input})
                        # 只打印简短结果，避免过多输出
                        result_preview = str(result)[:30] + ("..." if len(str(result)) > 30 else "")
                        print(f"{name} 结果: {result_preview}")
                    except Exception as e:
                        print(f"{name} 出错: {e}")
        
        # 打印统计报告
        print(f"\n===== {model_name} 分类器性能统计 =====")
        global_timer.print_report()
        
        # 保存报告到文件
        if save_report:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_file = f"classifiers_speed_test_{model_name}_{timestamp}.txt"
            
            with open(report_file, "w", encoding="utf-8") as f:
                stats = global_timer.get_stats()
                
                f.write(f"===== {model_name} 分类器性能测试报告 =====\n")
                f.write(f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"测试输入数: {len(test_inputs)}\n\n")
                
                summary = stats.pop("_summary_", {})
                f.write(f"总分类器数: {len(classifiers)}\n")
                f.write(f"总调用次数: {summary.get('total_calls', 0)}\n")
                f.write(f"总耗时: {summary.get('total_time', 0):.4f} 秒\n\n")
                
                # 按分类器类型分组统计
                intent_classifiers_time = 0
                other_generators_time = 0
                creation_time = 0
                
                # 按总时间排序
                sorted_stats = sorted(
                    [(name, data) for name, data in stats.items()],
                    key=lambda x: x[1].get('total', 0),
                    reverse=True
                )
                
                # 按类型分组
                for name, data in sorted_stats:
                    if "create_intention_classifiers" in name:
                        creation_time += data.get('total', 0)
                    elif "create_other_generators" in name:
                        creation_time += data.get('total', 0)
                    elif any(classifier in name for classifier in ["intention", "score", "province", "electives", "question", "info"]):
                        intent_classifiers_time += data.get('total', 0)
                    else:
                        other_generators_time += data.get('total', 0)
                
                f.write("===== 分类器类型分组统计 =====\n")
                f.write(f"意图识别分类器总时间: {intent_classifiers_time:.4f} 秒\n")
                f.write(f"其他生成器总时间: {other_generators_time:.4f} 秒\n")
                f.write(f"分类器创建时间: {creation_time:.4f} 秒\n\n")
                
                f.write("===== 详细统计 =====\n")
                for name, data in sorted_stats:
                    f.write(f"\n分类器/函数: {name}\n")
                    f.write(f"  调用次数: {data.get('calls', 0)}\n")
                    f.write(f"  总时间: {data.get('total', 0):.4f} 秒\n")
                    f.write(f"  平均时间: {data.get('avg', 0):.4f} 秒\n")
                    f.write(f"  最短时间: {data.get('min', 0):.4f} 秒\n")
                    f.write(f"  最长时间: {data.get('max', 0):.4f} 秒\n")
                    f.write(f"  中位数时间: {data.get('median', 0):.4f} 秒\n")
                    f.write(f"  标准差: {data.get('std_dev', 0):.4f} 秒\n")
                
                # 添加测试输入
                f.write("\n===== 测试输入 =====\n")
                for i, test_input in enumerate(test_inputs):
                    f.write(f"输入 {i+1}: {test_input}\n\n")
            
            print(f"报告已保存到: {report_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='测试高考LLM模型分类器性能')
    parser.add_argument('--models', nargs='+', choices=['qwen', 'api', 'deepseek', 'all'],
                        default=['all'], help='要测试的模型类型')
    parser.add_argument('--no-save', action='store_true', help='不保存报告')
    
    args = parser.parse_args()
    
    asyncio.run(test_classifiers(
        models_to_test=args.models,
        save_report=not args.no_save
    ))