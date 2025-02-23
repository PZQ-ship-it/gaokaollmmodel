import os,sys
from typing import List
import re
from langchain_core.messages import (
    BaseMessage,
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
import jieba.analyse
import os
import pickle

import pandas as pd
from langchain_core.documents import Document

column_translation = {
    'year': '年份',
    'province_id': '省份编码',
    'university_code': '院校代码',
    'university_name':'学校名称',
    'major_name':'专业名称',
    'min_score': '最低分',
    'min_rank': '最低位次',
    'subject_requirements': '选科要求',
    'admission_batch':'录取批次',
    'subjection':'隶属',
    'level':'办学层次',
    'university_type':'办学类型',
    'nature':'学校性质',
    'is_double_first_class': '是否双一流',
    'is_985':'是否985',
    'is_211':'是否211',
    'city_name':'城市',
    'website':'网址',
    'admission_province_id':'录取省份',
}

postgres_column_translation = {
    'year': '年份',
    'province_id': '省份编码',
    'university_code': '院校代码',
    'university_name': '学校名称',
    'major_name': '专业名称',
    'min_score': '最低分',
    'min_rank': '最低位次',
    'subject_requirements': '选科要求',
    'admission_batch': '录取批次',
    'subjection': '隶属',
    'level': '办学层次',
    'university_type': '办学类型',
    'nature': '学校性质',
    'double_first_class': '是否双一流',
    'college985': '是否985',
    'college211': '是否211',
    'city_name': '城市',
    'website': '网址',
    'admission_province_id': '录取省份',
}

province_name_dict = {
    "北京": 1,
    "天津": 2,
    "河北": 3,
    "山西": 4,
    "内蒙古": 5,
    "辽宁": 6,
    "吉林": 7,
    "黑龙江": 8,
    "上海": 9,
    "江苏": 10,
    "浙江": 11,
    "安徽": 12,
    "福建": 13,
    "江西": 14,
    "山东": 15,
    "河南": 16,
    "湖北": 17,
    "湖南": 18,
    "广东": 19,
    "广西": 20,
    "海南": 21,
    "重庆": 22,
    "四川": 23,
    "贵州": 24,
    "云南": 25,
    "西藏": 26,
    "陕西": 27,
    "甘肃": 28,
    "青海": 29,
    "宁夏": 30,
    "新疆": 31,
    "台湾": 32,
    "香港": 33,
    "澳门": 34,
}

province_id_dict = {v:k for k, v in province_name_dict.items()}

def read_csv_and_store_document(filename, separator=', '):
    global column_translation, province_name_dict
    province_name_dict = {str(v):k for k, v in province_name_dict.items()}

    # 先只读取CSV文件的前几行或者只读取列名以确定列的数量
    nrows_to_check = 1  # 只读取一行来检查列的数量
    df_temp = pd.read_csv(filename, nrows=nrows_to_check)
    # 获取列的数量
    num_columns = len(df_temp.columns)

    documents = []
    df = pd.read_csv(filename,
                     dtype={i: "str" for i in range(num_columns)}
                     )
    # 列名从英文转换为中文
    df.rename(columns=column_translation, inplace=True)

    for index, row in df.iterrows():
        modified_row = []
        for col, item in zip(df.columns, row):
            if col == '省份编码':
                continue
                
            if col == '是否双一流' and item == '1':
                modified_item = '是'
            elif col == '是否双一流' and item == '0':
                modified_item = '否'
            elif col == '是否985' and item == '1':
                modified_item = '是'
            elif col == '是否985' and item == '0':
                modified_item = '否'
            elif col == '是否211' and item == '1':
                modified_item = '是'
            elif col == '是否211' and item == '0':
                modified_item = '否'
            elif col == '录取省份':
                modified_item = province_name_dict[item]
            elif pd.isna(item):   
                modified_item = '无'
            else:
                modified_item = item
            modified_row.append(f"{col}:{str(modified_item)}")
        
        row_str = separator.join(modified_row)

        document = Document(page_content=row_str, metadata={"row": index + 1})
        documents.append(document)
    return documents


def create_dir(path: str) -> None:
    if not os.path.exists(path):
        os.mkdir(path)


def save_object_to_pkl(filename: str, obj: object) -> None:
    with open(filename, 'wb') as file:
        pickle.dump(obj, file)


def load_object_from_pkl(filename: str):
    with open(filename, 'rb') as file:
        obj = pickle.load(file)
    return obj


def append_to_new_pkl(filename, new_data):
    with open(filename, 'ab') as file:
        pickle.dump(new_data, file)

def check_dir_and_make_if_not_exists(data_path) -> None:
    if not os.path.exists(data_path):
        os.makedirs(data_path)

def preprocess_func_jieba_keyword_tfidf(text: str) -> List[str]:
    return jieba.analyse.extract_tags(text)

def concat_history_and_content(history: List[dict], content: str) -> str:
    messages = []
    for hist in history:
        message = list(hist.keys())[0]
        message_type = list(hist.values())[0]

        if message_type == '0':
            messages.append(HumanMessage(message))
        else:
            messages.append(AIMessage(message))
    messages.append(HumanMessage(content))
    
    # for index, hist in enumerate(history):
    #     if index % 2 == 0:
    #         messages.append(HumanMessage(hist))
    #     else:
    #         messages.append(AIMessage(hist))
    # messages.append(HumanMessage(content))
    return messages

def save_class_help_to_log(class_obj):
    # 获取类名
    class_name = class_obj.__class__.__name__ if not isinstance(class_obj, type) else class_obj.__name__
    # 定义日志文件路径
    log_file_path = f'{class_name}_help.log'
    
    # 打开日志文件并重定向标准输出到该文件（追加模式）
    with open(log_file_path, 'a', encoding='utf-8') as log_file:
        # 保存当前的标准输出
        original_stdout = sys.stdout
        try:
            # 重定向标准输出到日志文件
            sys.stdout = log_file
            # 调用 help() 函数
            help(class_obj)
        finally:
            # 恢复标准输出
            sys.stdout = original_stdout

    print(f"帮助文档已保存到 {log_file_path}")

def extract_province_score_and_query_text(filter_result):
    def parse_filter_result(result):
        parts = result.split()
        if len(parts) < 4:
            return None
        
        try:
            score = int(parts[0]) if parts[0] != "None" else None
            province = parts[1] if parts[1] != "None" else None
            province_id = province_name_dict[province] if province else None
            subjects = parts[2].split(',') if parts[2] != "None" else None
            
            query_text_str = " ".join(parts[3:])
            query_text_parts = re.findall(r'([^,]+),(\d+)', query_text_str)
            query_text = [(text, int(weight)) for text, weight in query_text_parts] if query_text_parts else None
            
            return score, province_id, subjects, query_text
        except (ValueError, KeyError):
            return None

    parsed_result = parse_filter_result(filter_result)
    
    if parsed_result is None:
        raise ValueError("filter_result 格式不正确")
    
    return parsed_result

def get_all_user_inputs(messages):
    user_inputs = []
    for message in messages:
        if isinstance(message, HumanMessage):
            user_inputs.append(message.content)
    return "\n\n".join(user_inputs)

def clean(res: str) -> str:
    res = re.sub(r'<think>.*?</think>','',res, flags=re.DOTALL)
    res = res.strip()
    return res

if __name__ == '__main__':
    # documents = read_csv_and_store_document(r"C:\Users\EighthMist\project\gao_kao_llm_model\data\all_data2.csv")
    # print(documents[0])
    # print(documents[1])
    # print(documents[2])
    test = ["123", "22222", "33"]
    # save_object_to_pkl("111.pkl", test)
    append_to_new_pkl("111.pkl", test)
    print(len(load_object_from_pkl("111.pkl")))

