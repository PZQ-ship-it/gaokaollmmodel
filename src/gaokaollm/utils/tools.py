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

province_score_line_dic = {
    "北京": 120,
    "天津": 120,
    "河北": 200,
    "山西": 180,
    "内蒙古": 160,
    "辽宁": 150,
    "吉林": 150,
    "黑龙江": 160,
    "上海": 100,
    "江苏": 220,
    "浙江": 269,
    "安徽": 200,
    "福建": 220,
    "江西": 240,
    "山东": 150,
    "河南": 185,
    "湖北": 200,
    "湖南": 200,
    "广东": 200,
    "广西": 200,
    "海南": 250,
    "重庆": 180,
    "四川": 150,
    "贵州": 180,
    "云南": 200,
    "西藏": 214,
    "陕西": 150,
    "甘肃": 160,
    "青海": 120,
    "宁夏": 200,
    "新疆": 140,
    "台湾": 0,    
    "香港": 0,    
    "澳门": 0     
}


def get_province_name(province_id: int) -> str:
    """
    根据省份编号返回省份名称。
    如果编号不存在，则返回 "未知省份"。
    """
    return province_id_dict.get(province_id, "未知省份")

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

# 在extract_province_score_and_query_text函数内部增加额外字段提取

def extract_all_fields_from_filter(filter_result):
    """
    从filter_result中提取所有标准字段，适应新的输出格式
    
    返回格式：
    {
        "school": 学校名称或None, 
        "major": 专业名称或None,
        "year": 年份或None,
        "province": 省份名称或None, 
        "province_id": 省份ID或None,
        "subjects": 选科列表或None,
        "score": 分数或None,
        "query_text": 查询文本列表或None
    }
    """
    fields = {
        "school": None,
        "major": None,
        "year": None,
        "province": None,
        "province_id": None,
        "subjects": None,
        "score": None,
        "query_text": None
    }
    
    # 按行分割结果
    lines = filter_result.split('\n')
    
    # 找到分隔符"####"的位置
    separator_index = -1
    for i, line in enumerate(lines):
        if "####" in line:
            separator_index = i
            break
    
    # 如果找到分隔符，从分隔符后的行开始解析
    if separator_index != -1 and separator_index + 1 < len(lines):
        # 获取分隔符后的有效行
        valid_lines = [line.strip() for line in lines[separator_index+1:] if line.strip()]
        
        # 按固定顺序解析各字段
        if len(valid_lines) >= 1:
            school = valid_lines[0].strip()
            fields["school"] = None if school == "无" else school
            
        if len(valid_lines) >= 2:
            major = valid_lines[1].strip()
            fields["major"] = None if major == "无" else major
            
        if len(valid_lines) >= 3:
            year = valid_lines[2].strip()
            fields["year"] = None if year == "无" else year
            
        if len(valid_lines) >= 4:
            province = valid_lines[3].strip()
            if province != "无":
                fields["province"] = province.replace("省", "").replace("市", "")
                # 查找省份ID
                try:
                    for name, id_value in province_name_dict.items():
                        if fields["province"] in name:
                            fields["province_id"] = id_value
                            break
                except (KeyError, TypeError):
                    pass
            
        if len(valid_lines) >= 5:
            subjects = valid_lines[4].strip()
            if subjects != "无":
                fields["subjects"] = [s.strip() for s in subjects.split(",") if s.strip()]
            
        if len(valid_lines) >= 6:
            score = valid_lines[5].strip()
            if score != "无":
                try:
                    fields["score"] = int(score)
                except ValueError:
                    print(f"无法将分数 '{score}' 转换为整数")
            
        if len(valid_lines) >= 7:
            query_text = valid_lines[6].strip()
            if query_text != "无,0":
                # 解析权重格式
                query_texts = []
                if ',' in query_text:
                    parts = query_text.split(',')
                    if len(parts) >= 2:
                        text = parts[0].strip()
                        try:
                            weight = float(parts[1].strip())
                            query_texts.append((text, weight))
                        except ValueError:
                            query_texts.append((text, 1.0))
                else:
                    # 如果没有权重格式，直接添加
                    query_texts.append((query_text, 1.0))
                
                if query_texts:
                    fields["query_text"] = query_texts
    else:
        # 如果没有找到分隔符，保留旧的处理逻辑
        # 按行分割结果(旧格式)
        lines = [line.strip() for line in filter_result.split('\n') if line.strip()]
        
        # 检查是否为旧格式（没有前缀的格式）
        if len(lines) >= 6 and not any("：" in line for line in lines[:6]):
            # 按顺序解析各个字段（旧格式）
            field_order = ["school", "major", "year", "province", "subjects", "score", "query_text"]
            
            for i, field_name in enumerate(field_order):
                if i < len(lines):
                    value = lines[i].strip()
                    
                    # 跳过"无"值
                    if value == "无":
                        continue
                    
                    if field_name == "province":
                        # 处理省份信息
                        province = value.replace("省", "").replace("市", "")
                        fields["province"] = province
                        # 查找省份ID
                        try:
                            for name, id_value in province_name_dict.items():
                                if province in name:
                                    fields["province_id"] = id_value
                                    break
                        except (KeyError, TypeError):
                            pass
                    elif field_name == "subjects":
                        # 处理选科信息
                        fields["subjects"] = [s.strip() for s in value.split(",") if s.strip()]
                    elif field_name == "score":
                        # 处理分数
                        try:
                            fields["score"] = int(value)
                        except ValueError:
                            print(f"无法将分数 '{value}' 转换为整数")
                    elif field_name == "query_text":
                        # 处理其他信息
                        if value != "无,0":
                            # 解析权重格式
                            query_texts = []
                            if ',' in value:
                                parts = value.split(',')
                                if len(parts) >= 2:
                                    text = parts[0].strip()
                                    try:
                                        weight = float(parts[1].strip())
                                        query_texts.append((text, weight))
                                    except ValueError:
                                        query_texts.append((text, 1.0))
                            else:
                                # 如果没有权重格式，直接添加
                                query_texts.append((value, 1.0))
                            
                            if query_texts:
                                fields["query_text"] = query_texts
                    else:
                        # 其他直接字段赋值
                        fields[field_name] = value
    
    return fields

def get_all_user_inputs(messages: List[BaseMessage]) -> str:
    """
    从传入的消息列表中提取所有 HumanMessage 的内容，
    并用两个换行符分隔后返回一个字符串。
    """
    user_inputs: List[str] = []
    for message in messages:
        if isinstance(message, HumanMessage):
            user_inputs.append(message.content)
    return "\n\n".join(user_inputs)

def get_all_agent_outputs(messages: List[BaseMessage]) -> str:
    """
    从传入的消息列表中提取所有 AIMessage 的内容，
    并用两个换行符分隔后返回一个字符串。
    """
    agent_outputs: List[str] = []
    for message in messages:
        if isinstance(message, AIMessage):
            agent_outputs.append(message.content)
    return "\n\n".join(agent_outputs)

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

def check_score_valid(score: int, province_id: int) -> bool:
    """
    检查分数是否合法：
      - 上海（province_id == 9）：0～660分
      - 海南（province_id == 21）：0～900分
      - 如果 province_id 为 0（未提取到），采用最宽松规则，允许0～900分
      - 其他省份：0～750分
    """
    if not isinstance(score, int):
        return False
    if score < 0:
        return False

    if province_id == 0:
        # 未提取到省份信息，采用最宽松规则
        return 0 <= score <= 900
    elif province_id == 9:
        return 0 <= score <= 660
    elif province_id == 21:
        return 0 <= score <= 900
    else:
        return 0 <= score <= 750


def check_elective_subjects_valid(electives: list, province_id: int) -> bool:
    """
    检查选科是否合法：
      - electives 必须为字符串列表（允许为空或部分填写，但长度不能超过3）
      - 如果填写的科目中存在非法科目，则返回 False
      - 对于特殊地区（台湾、香港、澳门），直接返回 True
      - 对于“3+1+2”模式（覆盖省份见 mode_3_1_2）：
            * 所有填写科目必须在 {物理, 历史, 化学, 生物, 政治, 地理} 内，
            * 当填写 3 科时必须满足：恰有 1 科在 {物理, 历史}（首选）且 2 科在 {化学, 生物, 政治, 地理}（再选），
              从而确保两科不会同时是物理和历史；
            * 当填写不足 3 科时，只要每科均属合法即可
      - 对于“3+3”模式（覆盖省份见 mode_3_3）：
            * 合法科目集合为 {物理, 化学, 生物, 政治, 历史, 地理}，对浙江（province_id==11）允许额外“技术”
            * 当填写不足 3 科时，只需检查各项是否合法
      - 对于其他省份，以及 province_id 为 0（未提取到省份），只要求每项均为非空字符串即可
    """
    if not isinstance(electives, list):
        return False

    # 清理每个科目，确保为非空字符串
    cleaned = []
    for subj in electives:
        if not isinstance(subj, str) or not subj.strip():
            return False
        cleaned.append(subj.strip())

    # 长度不得超过3
    if len(cleaned) > 3:
        return False

    # 如果没有填写任何科目，则允许（返回 True）
    if len(cleaned) == 0:
        return True

    # 定义模式覆盖的省份（与 tools.py 中保持一致）
    mode_3_1_2 = {
        province_name_dict["广东"], province_name_dict["河北"], province_name_dict["江苏"],
        province_name_dict["福建"], province_name_dict["湖南"], province_name_dict["湖北"],
        province_name_dict["辽宁"], province_name_dict["重庆"], province_name_dict["安徽"],
        province_name_dict["江西"], province_name_dict["黑龙江"], province_name_dict["甘肃"],
        province_name_dict["广西"], province_name_dict["贵州"], province_name_dict["吉林"],
        province_name_dict["山西"], province_name_dict["河南"], province_name_dict["陕西"],
        province_name_dict["内蒙古"], province_name_dict["四川"], province_name_dict["宁夏"],
        province_name_dict["云南"], province_name_dict["青海"], province_name_dict["新疆"],
    }
    mode_3_3 = {
        province_name_dict["北京"], province_name_dict["上海"],
        province_name_dict["天津"], province_name_dict["山东"],
        province_name_dict["浙江"], province_name_dict["海南"],
    }
    special_regions = {
        province_name_dict["台湾"], province_name_dict["香港"], province_name_dict["澳门"],
    }

    # 对于特殊地区，直接通过校验
    if province_id in special_regions:
        return True

    # 如果没有提取到省份（province_id 为 0），采用最宽松标准：只检查每项为非空字符串
    if province_id == 0:
        return True

    # 对于“3+1+2”模式
    if province_id in mode_3_1_2:
        legal_set = {"物理", "历史", "化学", "生物", "政治", "地理"}
        if not all(subj in legal_set for subj in cleaned):
            return False
        if len(cleaned) == 3:
            group1 = {"物理", "历史"}  # 首选科目（二选一）
            group2 = {"化学", "生物", "政治", "地理"}  # 再选科目（四选二）
            count_g1 = sum(1 for subj in cleaned if subj in group1)
            count_g2 = sum(1 for subj in cleaned if subj in group2)
            return count_g1 == 1 and count_g2 == 2
        elif len(cleaned) == 2:
            group1 = {"物理", "历史"}
            group2 = {"化学", "生物", "政治", "地理"}
            count_g1 = sum(1 for subj in cleaned if subj in group1)
            count_g2 = sum(1 for subj in cleaned if subj in group2)
            return count_g1 == 1 and count_g2 == 1
        else:
            # 不足2科时，只要每项都在合法范围内即可
            return True

    # 对于“3+3”模式
    if province_id in mode_3_3:
        allowed = {"物理", "化学", "生物", "政治", "历史", "地理"}
        if province_id == province_name_dict["浙江"]:
            allowed.add("技术")
        if not all(subj in allowed for subj in cleaned):
            return False
        return True

    # 对于其他省份，只要求每项为非空字符串即可
    return True

def check_score_low(score: int, province_id: int = None) -> bool:
    """
    检查分数是否达到该省投档线：
      - 如果提供了省份，检查分数是否达到该省的投档线
      - 如果没有提供省份，按照最宽松的标准（所有省份中最低的投档线）进行检查
      
    Args:
        score: 需要检查的分数
        province: 省份名称（可选）
        
    Returns:
        bool: 如果分数达到或超过投档线则返回 True，否则返回 False
    """
    if not isinstance(score, int) or score < 0:
        return True
    
    if province_id ==0:
        return False
    elif province_id is not None:
        province = get_province_name(province_id)
    
    if province is not None and province in province_score_line_dic:
        # 检查是否达到特定省份的投档线
        return score < province_score_line_dic[province]
    else:
        pass
    
def validate_subjects(subject_req: str, user_subjects: list[str]) -> bool:
    srs = re.split(r'[，,]', subject_req)
    # print(f"[DEBUG] Original: '{subject_req}', Stripped: '{srs}'")

    if srs == "" or srs == "不限":
        # print("[DEBUG] Subject requirements are empty or unlimited.")
        return True
    for sr in srs:
        must_pattern = re.findall(r"([\u4e00-\u9fa5A-Z]+)必选", sr)
        # print(f"[DEBUG] Must pattern: {must_pattern}")
        for m in must_pattern:
            if m not in user_subjects:
                # print(f"[DEBUG] '{m}' is required but not in user_subjects.")
                return False

        two_required_pattern = re.findall(r"([\u4e00-\u9fa5A-Z]+)[、,]([\u4e00-\u9fa5A-Z]+)\(2科必选\)", sr)
        # print(f"[DEBUG] Two required pattern: {two_required_pattern}")
        for g1, g2 in two_required_pattern:
            if not (g1 in user_subjects and g2 in user_subjects):
                # print(f"[DEBUG] '{g1}', '{g2}' both required but not satisfied.")
                return False

        three_optional_pattern = re.findall(r"([\u4e00-\u9fa5A-Z]+)/([\u4e00-\u9fa5A-Z]+)/([\u4e00-\u9fa5A-Z]+)\(3选1\)", sr)
        # print(f"[DEBUG] Three optional pattern: {three_optional_pattern}")
        for g1, g2, g3 in three_optional_pattern:
            if not (g1 in user_subjects or g2 in user_subjects or g3 in user_subjects):
                # print(f"[DEBUG] One of '{g1}', '{g2}', '{g3}' must be chosen but not found.")
                return False

        primary = re.search(r"首选([\u4e00-\u9fa5A-Z]+)", sr)
        if primary:
            # print(f"[DEBUG] Primary subject: {primary.group(1)}")
            if primary.group(1) not in user_subjects:
                # print(f"[DEBUG] Primary subject '{primary.group(1)}' missing.")
                return False

        secondary = re.search(r"再选([\u4e00-\u9fa5A-Z/]+)", sr)
        if secondary:
            opts = secondary.group(1).split('/')
            # print(f"[DEBUG] Secondary options: {opts}")
            if "不限" in opts:
                # print("[DEBUG] No secondary subject requirements.")
                return True
            if not any(o in user_subjects for o in opts):
                # print(f"[DEBUG] None of '{opts}' present in user_subjects.")
                return False

    # print("[DEBUG] Subject requirements satisfied.")
    return True