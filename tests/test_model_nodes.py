import sys
import os
import time
import asyncio
import statistics
from datetime import datetime
import argparse
from collections import defaultdict
import logging

# 获取项目根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.gaokaollm.utils.llm_wrapper import model_manager, global_timer
from src.gaokaollm.agent.config.settings import OPENAI_API_BASE, OPENAI_API_KEY, MODEL_NAME
from src.gaokaollm.agent import create_gaokao_agent
from langchain_core.messages import HumanMessage
from src.gaokaollm.agent.rag.mixrag.manager import VectorDatabaseManager
from src.gaokaollm.agent.rag.mixrag.database_redis import RedisDatabase
from src.gaokaollm.utils.timer import time_this, time_block
from src.gaokaollm.utils.tools import concat_history_and_content
from langchain.callbacks import get_openai_callback

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# LLM调用名称的中文映射
LLM_NAME_MAPPING = {
    # LLM调用函数
    "llm_call_filter_generator": "关键词提取调用",
    "llm_call_intercept_generator": "社交型对话检测调用",
    "llm_call_rewrite_generator": "问题改写调用",
    "llm_call_safety_classifier": "安全检查调用",
    "llm_call_intention_recognition_classifier": "意图识别调用",
    "llm_call_gaokao_question_classification_classifier": "高考问题分类调用",
    "llm_call_close_question_classification_classifier": "封闭式问题分类调用",
    "llm_call_close_question_detail_classification_classifier": "封闭式问题细分类调用",
    "llm_call_open_question_classification_classifier": "开放式问题分类调用",
    "llm_call_agent": "AI回答生成调用",
    "llm_call_summary_generator": "摘要生成调用",
    "llm_call_aggregation_generator": "信息聚合调用"
}

# 模型名称中文映射
MODEL_NAME_MAPPING = {
    "qwen-local": "本地千问模型",
    "qwen-api": "API千问模型",
    "qwen-deepseek": "千问+DeepSeek混合模型"
}

EMBEDDING_WAIT_MAPPING = {
    "designed_retriever_embeddings_wait": "志愿检索向量计算等待",
    "combined_retriever_embeddings_wait": "综合检索向量计算等待",
    "university_score_retriever_embeddings_wait": "分数线检索向量计算等待",
    "search_with_filters_vectorized": "向量化分层检索",
    "search_without_segmentation_vectorized": "向量化备选检索"
}

DB_RERANK_NAME_MAPPING = {
    "search_with_filters_vectorized": "志愿分层检索",
    "search_without_segmentation_vectorized": "志愿备选检索", 
    "rerank": "结果重排序",
    "search_university_scores_subject_requirement_criteria_vectorized": "大学选科分数线向量检索",
    "search_combined_info_vectorized": "综合信息向量检索"
}

SEARCH_STEP_MAPPING = {
    # search_with_filters 子步骤
    "search_with_filters_embed_query": "查询向量嵌入计算",
    "search_with_filters_db_query": "数据库查询执行",
    "search_with_filters_data_filtering": "向量数据转换和过滤",
    "search_with_filters_similarity_calc": "相似度计算",
    "search_with_filters_categorize_sort": "结果分类和排序",
    "search_with_filters_format_results": "结果格式化",
    
    # search_without_segmentation 子步骤
    "search_without_segmentation_preprocess": "数据预处理",
    "search_without_segmentation_embed_query": "查询向量嵌入计算",
    "search_without_segmentation_db_query": "数据库查询执行", 
    "search_without_segmentation_data_filtering": "向量数据转换和过滤",
    "search_without_segmentation_similarity_calc": "相似度计算",
    "search_without_segmentation_sort_format": "结果排序和格式化"
}


async def test_node_performance(models_to_test=None, prompts_to_test=None, save_report=True, with_history=False):
    """
    测试不同模型在不同节点的性能表现
    
    参数:
        models_to_test: 要测试的模型列表 ['qwen', 'api', 'deepseek', 'all']
        prompts_to_test: 要测试的提示数量，默认为全部
        save_report: 是否保存报告到文件
        with_history: 是否使用累积对话历史进行测试
    """
    
    # 初始化数据
    logger.info("初始化模型...")
    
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
        logger.warning(f"无法加载deepseek模型: {e}")
    
    # 测试提示
    all_test_prompts = [
    "我来自河北，考了700分，选了历史科学生物，想读金融专业，请为我推荐志愿",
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
    "我来自河北，考了800分，选了历史政治生物，想读金融专业，请为我推荐志愿",
    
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
    
    # 如果指定了要测试的提示数量，则只使用前N个
    test_prompts = all_test_prompts
    if prompts_to_test and prompts_to_test < len(all_test_prompts):
        test_prompts = all_test_prompts[:prompts_to_test]
    
    test_count = len(test_prompts)
    
    # 初始化向量数据库
    admission_scores_database = VectorDatabaseManager.get_database("admission_scores_cn")
    
    # 设置测试用户信息
    redis_db = RedisDatabase()
    test_uid = "test_speed"
    empty_value = {
        "province_id": "3",
        "elective_subjects": "物理, 生物, 政治",
        "score": "666"
    }
    
    if not redis_db.get_key(test_uid):
        redis_db.create_key(test_uid, empty_value)
    
    # 根据指定的模型选择测试配置
    model_configs = []
    
    if not models_to_test or 'all' in models_to_test or 'qwen' in models_to_test:
        model_configs.append({"name": "qwen-local", "llm": "qwen", "core_llm": "qwen"})
    
    if (not models_to_test or 'all' in models_to_test or 'api' in models_to_test) and model_manager.get_model("qwen-api"):
        model_configs.append({"name": "qwen-api", "llm": "qwen-api", "core_llm": "qwen-api"})
    
    if (not models_to_test or 'all' in models_to_test or 'deepseek' in models_to_test) and model_manager.get_model("deepseek"):
        model_configs.append({"name": "qwen-deepseek", "llm": "qwen", "core_llm": "deepseek"})
    
    # 测试每一种模型配置
    for config in model_configs:
        logger.info(f"测试配置: {config['name']}")
        global_timer.reset()
        
        # 获取模型实例
        llm = model_manager.get_model(config["llm"]).llm
        core_llm = model_manager.get_model(config["core_llm"]).llm
        
        # 创建agent
        with time_block(f"{config['name']}_agent_creation"):
            agent = create_gaokao_agent(
                llm=llm,
                core_llm=core_llm,
                main_database=admission_scores_database
            )
        
        # 记录测试总耗时和每个请求的处理时间
        total_test_start_time = time.time()
        request_times = []  # 存储每个请求的实际处理时间
        history = []
        
        # 测试每一个提示
        for i, prompt in enumerate(test_prompts):
            logger.info(f"处理提示 {i+1}/{len(test_prompts)}: {prompt[:50]}...")
            
            # 根据是否使用历史构造输入
            if with_history:
                # 使用历史记录调用agent
                _input = {
                    "messages": concat_history_and_content(history, prompt),
                    "private_info": test_uid
                }
            else:
                # 不使用历史记录，每次都是新对话
                message = HumanMessage(content=prompt)
                _input = {
                    "messages": [message],
                    "private_info": test_uid
                }
            
            # 使用LangChain callback追踪token使用
            token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            
            # 直接测量整个请求的处理时间
            request_start_time = time.time()
            
            # 使用OpenAI回调跟踪token使用量
            try:
                with get_openai_callback() as cb:
                    response = await agent.ainvoke(_input)
                    token_usage = {
                        "prompt_tokens": cb.prompt_tokens,
                        "completion_tokens": cb.completion_tokens,
                        "total_tokens": cb.total_tokens
                    }
                    
                    # 如果使用历史，则添加当前对话到历史中
                    if with_history:
                        response_content = response["messages"][-1].content
                        history.append({prompt: "0"})  # 用户消息
                        history.append({response_content: "1"})  # AI消息
                        
                        # 限制历史长度，避免过长
                        if len(history) > 40:  # 保留最近的对话
                            history = history[-40:]
            except Exception as e:
                logger.error(f"处理提示时出错: {e}")
                
            # 计算实际请求处理时间并记录
            request_processing_time = time.time() - request_start_time
            request_times.append(request_processing_time)
            
            logger.info(f"  提示处理完成，耗时: {request_processing_time:.2f}秒")
        
        # 计算总测试时间
        total_test_time = time.time() - total_test_start_time
        
        # 计算请求时间的关键统计数据
        request_time_stats = {}
        if request_times:
            request_time_stats = {
                "mean": statistics.mean(request_times),
                "median": statistics.median(request_times),
                "min": min(request_times),
                "max": max(request_times),
                "std_dev": statistics.stdev(request_times) if len(request_times) > 1 else 0
            }
        else:
            request_time_stats = {
                "mean": 0,
                "median": 0,
                "min": 0,
                "max": 0,
                "std_dev": 0
            }
        
        # 获取统计数据用于报告
        stats = global_timer.get_stats()
        summary = stats.pop("_summary_", {})
        total_time = summary.get('total_time', 1)
        
        # 按总时间排序
        sorted_stats = sorted(
            [(name, data) for name, data in stats.items()],
            key=lambda x: x[1].get('total', 0),
            reverse=True
        )
        
        # 分组统计
        node_times = {
            "agent_node": 0.0,
            "其他节点": 0.0,
            "LLM调用": 0.0,
            "数据库操作": 0.0,
            "重排序操作": 0.0,
            "其他操作": 0.0
        }

        llm_call_stats = {
            "总调用次数": 0,
            "总调用时间": 0.0,
            "平均调用时间": 0.0,
            "占总时间比例": 0.0
        }
        
        node_counts = defaultdict(int)
        llm_calls = []
        db_operations = []
        rerank_operations = []
        
        # 统计分类逻辑
        for name, data in sorted_stats:
            if name == "agent_node":
                node_times["agent_node"] += data.get('total', 0)
                node_counts["agent_node"] += data.get('calls', 0)
            elif name.endswith("node") or name == "university_score_subject_requirement_criteria_func":
                node_times["其他节点"] += data.get('total', 0)
                node_counts["其他节点"] += data.get('calls', 0)
            elif name.startswith("llm_call_"):
                node_times["LLM调用"] += data.get('total', 0)
                node_counts["LLM调用"] += data.get('calls', 0)
                llm_calls.append((name, data))
            elif name in ["search_with_filters", "search_without_segmentation"]:
                node_times["数据库操作"] += data.get('total', 0)
                node_counts["数据库操作"] += data.get('calls', 0)
                db_operations.append((name, data))
            elif name == "rerank":
                node_times["重排序操作"] += data.get('total', 0)
                node_counts["重排序操作"] += data.get('calls', 0)
                rerank_operations.append((name, data))
            else:
                node_times["其他操作"] += data.get('total', 0)
                node_counts["其他操作"] += data.get('calls', 0)
                
        # 处理LLM调用统计
        if llm_calls:
            llm_call_stats["总调用次数"] = node_counts["LLM调用"]
            llm_call_stats["总调用时间"] = node_times["LLM调用"]
            llm_call_stats["平均调用时间"] = node_times["LLM调用"] / node_counts["LLM调用"] if node_counts["LLM调用"] > 0 else 0
            llm_call_stats["占总时间比例"] = (node_times["LLM调用"] / total_time * 100) if total_time > 0 else 0

        # 生成并保存报告
        if save_report:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join(project_root, "speed_output")
            os.makedirs(output_dir, exist_ok=True)
            history_tag = "_with_history" if with_history else ""
            model_name_zh = MODEL_NAME_MAPPING.get(config['name'], config['name'])
            filename = f"node_speed_test_{model_name_zh}{history_tag}_{timestamp}.txt"
            
            with open(filename, "w", encoding="utf-8") as f:
                # 1. 主要性能指标
                f.write(f"指标\t值\n")
                f.write(f"测试模型\t{model_name_zh}\n")
                f.write(f"使用历史对话\t{'是' if with_history else '否'}\n")
                f.write(f"测试样本数量\t{test_count}\n")
                
                # 请求处理时间统计
                f.write(f"\n请求处理时间统计 (秒)\n")
                f.write(f"平均时间\t{request_time_stats['mean']:.4f}\n")
                f.write(f"中位数时间\t{request_time_stats['median']:.4f}\n")
                f.write(f"最小时间\t{request_time_stats['min']:.4f}\n")
                f.write(f"最大时间\t{request_time_stats['max']:.4f}\n")
                f.write(f"标准差\t{request_time_stats['std_dev']:.4f}\n")
                
                # 添加请求处理时间详情
                f.write(f"\n请求处理时间详情 (秒)\n")
                for i, time_value in enumerate(request_times):
                    f.write(f"请求 {i+1}\t{time_value:.4f}\n")
                    
                # 2. 数据库操作详细统计
                f.write(f"\n数据库操作详细统计\t平均调用次数\t平均时间 (秒/次)\t占数据库总时间 (%)\n")
                db_stats = {}
                ai_response_time = 0
                ai_response_calls = 0
                for name, data in sorted_stats:
                    if name == "agent_node":
                        ai_response_time = data.get('avg', 0)
                        ai_response_calls = data.get('calls', 0)
                        break
                for name, data in db_operations:
                    display_name = DB_RERANK_NAME_MAPPING.get(name, name)
                    calls = data.get('calls', 0)
                    avg_calls = calls / test_count  # 平均每个提示调用次数
                    total = data.get('total', 0)
                    avg_time = data.get('avg', 0)
                    percent = (total / node_times["数据库操作"] * 100) if node_times["数据库操作"] > 0 else 0
                    db_stats[display_name] = (avg_calls, avg_time, percent)
                
                sorted_db_stats = sorted(db_stats.items(), key=lambda x: x[1][2], reverse=True)
                for name, (avg_calls, avg_time, percent) in sorted_db_stats:
                    f.write(f"{name}\t{avg_calls:.2f}\t{avg_time:.4f}\t{percent:.2f}\n")
                
                # 3. 重排序操作详细统计
                f.write(f"\n重排序操作详细统计\t平均调用次数\t平均时间 (秒/次)\t占重排序总时间 (%)\n")
                rerank_stats = {}
                for name, data in rerank_operations:
                    display_name = DB_RERANK_NAME_MAPPING.get(name, name)
                    calls = data.get('calls', 0)
                    avg_calls = calls / test_count  # 平均每个提示调用次数
                    total = data.get('total', 0)
                    avg_time = data.get('avg', 0)
                    percent = (total / node_times["重排序操作"] * 100) if node_times["重排序操作"] > 0 else 0
                    rerank_stats[display_name] = (avg_calls, avg_time, percent)

                sorted_rerank_stats = sorted(rerank_stats.items(), key=lambda x: x[1][2], reverse=True)
                for name, (avg_calls, avg_time, percent) in sorted_rerank_stats:
                    f.write(f"{name}\t{avg_calls:.2f}\t{avg_time:.4f}\t{percent:.2f}\n")

                # 4. 节点时间统计
                f.write(f"\nAI回答节点平均时间\t{ai_response_time:.4f}秒\n")
                f.write(f"LLM调用平均时间\t{llm_call_stats['平均调用时间']:.4f}秒/次\n")
                
                # 5. 节点用时统计
                f.write(f"\n节点用时\t平均时间 (秒)\n")
                
                # 收集所有节点数据
                node_stats = {}
                for name, data in sorted_stats:
                    if name.endswith("_node"):
                        node_name = name
                        if node_name == "security_check_node":
                            node_name = "安全检查节点"  
                        elif node_name == "state_trace_node":
                            node_name = "状态追踪节点"
                        elif node_name == "rewrite_node":
                            node_name = "重写节点"
                        elif node_name == "check_rewrite_consistency_node":
                            node_name = "重写检查节点"
                        elif node_name == "intention_recognition_node":
                            node_name = "意图识别节点"
                        elif node_name == "designed_retriever_node":
                            node_name = "志愿检索节点"
                        elif node_name == "subject_requirement_retriever_node":
                            node_name = "选科要求检索节点"
                        elif node_name == "university_score_retriever_node":
                            node_name = "分数线检索节点"
                        elif node_name == "combined_retriever_node":
                            node_name = "分数线与选科要求检索节点"
                        elif node_name == "agent_node":
                            node_name = "AI回答节点"
                        
                        node_stats[node_name] = data.get('avg', 0)
                
                # 按时间降序排列
                sorted_nodes = sorted(node_stats.items(), key=lambda x: x[1], reverse=True)
                for node_name, avg_time in sorted_nodes:
                    f.write(f"{node_name}\t{avg_time:.4f}\n")
                
                # 6. LLM调用详细统计
                f.write(f"\nLLM调用详细统计\t平均调用次数\t平均时间 (秒/次)\t占LLM总时间 (%)\n")
                
                llm_stats = {}
                
                # 收集和处理LLM调用统计
                for name, data in sorted(llm_calls, key=lambda x: x[1].get('total', 0), reverse=True):
                    # 只处理非create类的调用
                    if not name.startswith("create_"):
                        display_name = LLM_NAME_MAPPING.get(name, name)
                            
                        calls = data.get('calls', 0)
                        avg_calls = calls / test_count  # 平均每个提示调用次数
                        total = data.get('total', 0)
                        avg_time = data.get('avg', 0)
                        percent = (total / node_times["LLM调用"] * 100) if node_times["LLM调用"] > 0 else 0
                        
                        llm_stats[display_name] = (avg_calls, avg_time, percent)
                
                # 按占总时间百分比降序排序
                sorted_llm_stats = sorted(llm_stats.items(), key=lambda x: x[1][2], reverse=True)
                
                for name, (avg_calls, avg_time, percent) in sorted_llm_stats:
                    f.write(f"{name}\t{avg_calls:.2f}\t{avg_time:.4f}\t{percent:.2f}\n")
                
                # 7. search_with_filters详细分析
                f.write(f"\nsearch_with_filters详细用时分析\t平均时间 (秒)\t占总时间 (%)\t平均调用次数\n")
                search_with_filters_details = {}
                
                # 查找search_with_filters的总时间
                swf_total = 0
                for name, data in sorted_stats:
                    if name == "search_with_filters":
                        swf_total = data.get('total', 0)
                        break
                
                for name, data in sorted_stats:
                    if name.startswith("search_with_filters_"):
                        # 使用中文映射名称
                        display_name = SEARCH_STEP_MAPPING.get(name, name)
                        avg_time = data.get('avg', 0)
                        total = data.get('total', 0)
                        calls = data.get('calls', 0)
                        avg_calls = calls / test_count  # 平均每个提示的调用次数
                        percent = (total / swf_total * 100) if swf_total > 0 else 0
                        search_with_filters_details[display_name] = (avg_time, percent, avg_calls)
                
                # 按时间占比排序
                sorted_details = sorted(search_with_filters_details.items(), key=lambda x: x[1][1], reverse=True)
                for name, (avg_time, percent, avg_calls) in sorted_details:
                    f.write(f"{name}\t{avg_time:.4f}\t{percent:.2f}\t{avg_calls:.2f}\n")
                
                # 8. search_without_segmentation详细分析
                f.write(f"\nsearch_without_segmentation详细用时分析\t平均时间 (秒)\t占总时间 (%)\t平均调用次数\n")
                search_without_segmentation_details = {}
                
                # 查找search_without_segmentation的总时间
                sws_total = 0
                for name, data in sorted_stats:
                    if name == "search_without_segmentation":
                        sws_total = data.get('total', 0)
                        break
                
                for name, data in sorted_stats:
                    if name.startswith("search_without_segmentation_"):
                        # 使用中文映射名称
                        display_name = SEARCH_STEP_MAPPING.get(name, name)
                        avg_time = data.get('avg', 0)
                        total = data.get('total', 0)
                        calls = data.get('calls', 0)
                        avg_calls = calls / test_count  # 平均每个提示的调用次数
                        percent = (total / sws_total * 100) if sws_total > 0 else 0
                        search_without_segmentation_details[display_name] = (avg_time, percent, avg_calls)
                
                # 按时间占比排序
                sorted_details = sorted(search_without_segmentation_details.items(), key=lambda x: x[1][1], reverse=True)
                for name, (avg_time, percent, avg_calls) in sorted_details:
                    f.write(f"{name}\t{avg_time:.4f}\t{percent:.2f}\t{avg_calls:.2f}\n")
                
                # 9. 向量计算等待时间统计
                f.write(f"\n向量计算等待时间统计\t平均时间 (秒)\t平均调用次数\t占总节点时间比例 (%)\n")
                embedding_wait_stats = {}
                
                for name, data in sorted_stats:
                    if name in [
                        "designed_retriever_embeddings_wait",
                        "combined_retriever_embeddings_wait", 
                        "university_score_retriever_embeddings_wait"
                    ]:
                        # 使用中文映射名称
                        display_name = EMBEDDING_WAIT_MAPPING.get(name, name)
                        avg_time = data.get('avg', 0)
                        total = data.get('total', 0)
                        calls = data.get('calls', 0)
                        avg_calls = calls / test_count  # 平均每个提示的调用次数
                        percent = (total / total_time * 100) if total_time > 0 else 0
                        embedding_wait_stats[display_name] = (avg_time, avg_calls, percent)
                
                # 按时间占比排序
                sorted_embedding_wait = sorted(embedding_wait_stats.items(), key=lambda x: x[1][2], reverse=True)
                for name, (avg_time, avg_calls, percent) in sorted_embedding_wait:
                    f.write(f"{name}\t{avg_time:.4f}\t{avg_calls:.2f}\t{percent:.2f}\n")
                
                # 10. 向量化搜索函数统计
                f.write(f"\n向量化搜索函数统计\t平均时间 (秒)\t平均调用次数\t占总搜索时间比例 (%)\n")
                vectorized_search_stats = {}
                
                # 计算所有搜索函数总时间
                total_search_time = 0
                for name, data in sorted_stats:
                    if name in ["search_with_filters", "search_without_segmentation", 
                                "search_with_filters_vectorized", "search_without_segmentation_vectorized"]:
                        total_search_time += data.get('total', 0)
                
                for name, data in sorted_stats:
                    if name in ["search_with_filters_vectorized", "search_without_segmentation_vectorized"]:
                        display_name = DB_RERANK_NAME_MAPPING.get(name, name)
                        avg_time = data.get('avg', 0)
                        total = data.get('total', 0)
                        calls = data.get('calls', 0)
                        avg_calls = calls / test_count  # 平均每个提示的调用次数
                        percent = (total / total_search_time * 100) if total_search_time > 0 else 0
                        vectorized_search_stats[display_name] = (avg_time, avg_calls, percent)
                
                # 按时间占比排序
                sorted_vectorized_search = sorted(vectorized_search_stats.items(), key=lambda x: x[1][2], reverse=True)
                for name, (avg_time, avg_calls, percent) in sorted_vectorized_search:
                    f.write(f"{name}\t{avg_time:.4f}\t{avg_calls:.2f}\t{percent:.2f}\n")
                    
            logger.info(f"报告已保存至: {filename}")
            filename = os.path.join(output_dir, filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='测试高考LLM模型节点性能')
    parser.add_argument('--models', nargs='+', choices=['qwen', 'api', 'deepseek', 'all', 'mixed'],
                        default=['qwen'], help='要测试的模型类型')
    parser.add_argument('--prompts', type=int, help='要测试的提示数量')
    parser.add_argument('--no-save', action='store_true', help='不保存报告')
    parser.add_argument('--with-history', action='store_true', help='使用累积的对话历史进行测试')

    args = parser.parse_args()
    
    asyncio.run(test_node_performance(
        models_to_test=args.models,
        prompts_to_test=args.prompts,
        save_report=not args.no_save,
        with_history=args.with_history
    ))