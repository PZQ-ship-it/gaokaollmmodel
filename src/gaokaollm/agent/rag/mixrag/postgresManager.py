import sys
import os
import re
import psycopg2
import json
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.utils.tools import postgres_column_translation 
import traceback
import logging
import re
from src.gaokaollm.utils.tools import province_name_dict, province_id_dict
from src.gaokaollm.agent.config.settings import MYSQL_DB, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER,POSTGRES_PASSWORD,POSTGRES_HOST,POSTGRES_DB,POSTGRES_USER
import random

logger = logging.getLogger(__name__)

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

class DatabaseManager:
    def __init__(self, dbname=POSTGRES_DB, user=POSTGRES_USER, password=POSTGRES_PASSWORD, host=POSTGRES_HOST):
        self.conn = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host
        )
        self.cur = self.conn.cursor()
        self.embeddings = CustomEmbeddings()

    def search_with_filters(self, year, province, score, query_texts, subjects=None, top_k=30):
        # 如果 query_texts 为 None，则赋值为空列表，避免后续报错
        if query_texts is None or query_texts == "" or query_texts == "无" or query_texts == []:
            query_texts = []
            
        # 1. 构造查询范围：min_score 在 [score-25, score+15]
        if query_texts:
            query_vectors = [(self.embeddings.embed_query(query_text), weight) for query_text, weight in query_texts]
        else:
            query_vectors = []
        query = """
        SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements, 
               admission_batch, level, double_first_class, college985, college211, 
               city_name, admission_province_id, vector_vector
        FROM documents_new
        WHERE year = %s AND admission_province_id = %s AND min_score >= %s - 25 AND min_score <= %s + 15;
        """
        self.cur.execute(query, (year, province, score, score))
        results = self.cur.fetchall()
        # 转换向量列为浮点数组
        results = [(r[:-1], json.loads(r[-1])) for r in results]
        # for result in results:
        #     print(f"Result: {result[0]}")
        print(f"subjects: {subjects}")
        # 2. 按科目信息过滤
        if subjects:
            filtered = []
            for r in results:
                req = r[0][6] or ""
                if validate_subjects(req, subjects):
                    filtered.append(r)
            results = filtered
        # print(f"Filtered: {results}")
        # 3. 计算相似度
        scored_results = []
        if not query_vectors:
            random.shuffle(results)
            scored_results = [(r[0], 0) for r in results]
        else:
            for r in results:
                total_sim = sum(self._cosine_similarity(query_vector, r[1]) * weight for query_vector, weight in query_vectors)
                scored_results.append((r[0], total_sim))
    
        # 4. 分段
        chong_list = []
        wen_list = []
        bao_list = []
        for row, sim in scored_results:
            min_score_val = int(row[4])  # 确保 min_score_val 是整数
            if score < min_score_val <= score + 15:
                chong_list.append((row, sim))
            elif score - 5 < min_score_val <= score:
                wen_list.append((row, sim))
            elif score - 25 < min_score_val <= score - 5:
                bao_list.append((row, sim))
    
        # 5. 分别排序后取 top_k
        chong_list.sort(key=lambda x: x[1], reverse=True)
        wen_list.sort(key=lambda x: x[1], reverse=True)
        bao_list.sort(key=lambda x: x[1], reverse=True)
    
        chong_res = self._format_results([(r, []) for r, _ in chong_list[:top_k]])
        wen_res = self._format_results([(r, []) for r, _ in wen_list[:top_k]])
        bao_res = self._format_results([(r, []) for r, _ in bao_list[:top_k]])
    
        # 6. 返回分段结果
        return {
            "可冲击": chong_res,
            "较稳妥": wen_res,
            "可保底": bao_res
        }
    
    def search_without_segmentation(self, year, province, score, query_texts, subjects=None, top_k=30):
        """
        与 search_with_filters 类似，但不进行分层处理，而是返回整体排序后的前 top_k 条记录。
        """
        if query_texts in [None, "", "无", []]:
            query_texts = []
            
        # 根据 score 选择查询条件
        if score > 500:
            query_condition = "min_score >= %s - 50"
        else:
            query_condition = "min_score < %s+ 100"
            
        if query_texts:
            query_vectors = [(self.embeddings.embed_query(query_text), weight) for query_text, weight in query_texts]
        else:
            query_vectors = []
            
        query = f"""
        SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements, 
               admission_batch, level, double_first_class, college985, college211, 
               city_name, admission_province_id, vector_vector
        FROM documents_new
        WHERE year = %s AND admission_province_id = %s AND {query_condition};
        """
        self.cur.execute(query, (year, province, score))
        results = self.cur.fetchall()
        results = [(r[:-1], json.loads(r[-1])) for r in results]
    
        if subjects:
            filtered = []
            for r in results:
                req = r[0][6] or ""
                if validate_subjects(req, subjects):
                    filtered.append(r)
            results = filtered
            
        scored_results = []
        if not query_vectors:
            random.shuffle(results)
            scored_results = [(r[0], 0) for r in results]
        else:
            for r in results:
                total_sim = sum(self._cosine_similarity(query_vector, r[1]) * weight for query_vector, weight in query_vectors)
                scored_results.append((r[0], total_sim))
                
        scored_results.sort(key=lambda x: x[1], reverse=True)
        formatted_results = self._format_results([(r, []) for r, _ in scored_results[:top_k]])
        
        return formatted_results
    
    def search(self, query_text, top_k=10):
        query_vector = self.embeddings.embed_query(query_text)
        query = """
        SELECT id, year, province_id, university_code, university_name, major_name, min_score, min_rank, subject_requirements, admission_batch, subjection, level, university_type, nature, double_first_class, college985, college211, city_name, website, admission_province_id, vector_vector
        FROM documents_new
        ORDER BY vector_vector <-> %s::vector
        LIMIT %s;
        """
        self.cur.execute(query, (query_vector, top_k))
        results = self.cur.fetchall()
        results = [(result[:-1], json.loads(result[-1])) for result in results]
        return self._format_results(results)

    def _cosine_similarity(self, vec1, vec2):
        dot_product = sum(p*q for p, q in zip(vec1, vec2))
        magnitude = (sum(v*v for v in vec1) * sum(w*w for w in vec2)) ** 0.5
        return dot_product / magnitude if magnitude else 0

    def _format_results(self, results):
        formatted_results = []
        for r in results:
            row = r[0]
            formatted = {
                "university_name": row[2],
                "major_name": row[3],
                "min_score": row[4],
                "city_name": row[12] if len(row) > 12 else ""
            }
            formatted_results.append(formatted)
        return [self._format_result_string(fr) for fr in formatted_results]
    
    def _format_result_string(self, result):
        return ', '.join([f"{postgres_column_translation[k]}:{v}" for k, v in result.items()])

    def close(self):
        self.cur.close()
        self.conn.close()

    def search_university_scores(self, year: str, university: str, major: str = None, province:str = None, other_info: str = None, top_k: int = 10) -> list:
        """
        查询大学分数线信息，结合向量相似度搜索
        
        Args:
            year: 年份
            university: 大学名称
            major: 专业名称，可选
            province: 省份名称，可选
            other_info: 其他信息（用于向量相似度匹配），可选
            top_k: 返回结果数量
            
        Returns:
            list: 分数线信息列表
        """
        return self.search_university_scores_subject_requirement_criteria(year, university, major, province, other_info,top_k,"university_scores")
    

    def search_subject_requirement(self, year: str, university: str, major: str = None, province:str = None, other_info: str = None, top_k: int = 10) -> list:
        """
        查询选科要求信息，结合向量相似度搜索
        """
        return self.search_university_scores_subject_requirement_criteria(year, university, major, province, other_info,top_k,"subject_requirement")

    def search_university_scores_subject_requirement_criteria(self, year: str, university: str, major: str = None, province: str = None, other_info: str = None, top_k: int = 10, type: str = '') -> list:
        try:
            if type == 'university_scores':
                init_query = """SELECT 
                    university_name,
                    major_name,
                    year,
                    min_score,
                    min_rank,
                    admission_batch,
                    admission_province_id,
                    vector_vector
                FROM documents_new"""
            elif type == 'subject_requirement':
                init_query = """SELECT 
                    university_name,
                    major_name,
                    year,
                    admission_province_id,
                    subject_requirements,
                    vector_vector
                FROM documents_new"""
            
            # 基础查询条件
            conditions = ["1=1"]
            params = []
            
            # 年份过滤：提取数字后进行匹配
            if year and "无" not in year:
                year_num = re.findall(r'\d+', year)
                if year_num:
                    conditions.append("year = %s")
                    params.append(f"{year_num[0]}")
            
            # 大学名称过滤：支持英文逗号分隔多个候选值，组合为 OR 条件
            if university and "无" not in university:
                uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                if uni_candidates:
                    conditions.append("({})".format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates])))
                    params.extend([f"%{u}%" for u in uni_candidates])
            
            # 专业名称过滤：支持英文逗号分隔多个候选值，组合为 OR 条件
            if major and "无" not in major:
                major_candidates = [m.strip() for m in major.split(",") if m.strip()]
                if major_candidates:
                    conditions.append("({})".format(" OR ".join(["major_name LIKE %s" for _ in major_candidates])))
                    params.extend([f"%{m}%" for m in major_candidates])
                    
            # 省份过滤，使用固定映射转换
            if province and "无" not in province:
                conditions.append("admission_province_id = %s")
                params.append(f"{province_name_dict[province]}")
            
            # 构建基础查询
            query = init_query + """
                WHERE {}
            """.format(" AND ".join(conditions))
            
            # 执行基础查询
            self.cur.execute(query, params)
            results = self.cur.fetchall()
            # print(f"results1: {results}")
            
            # 如果结果为空且存在大学名称，则尝试只使用大学条件进行搜索
            if not results and university and "无" not in university:
                uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                if uni_candidates:
                    query = init_query + """
                    WHERE ({})
                    """.format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates]))
                    self.cur.execute(query, [f"%{u}%" for u in uni_candidates])
                    results = self.cur.fetchall()
                    # print(f"results2: {results}")
            
            # 根据 other_info 使用向量相似度对结果进行排序
            if other_info and results:
                query_vector = self.embeddings.embed_query(other_info)
                results = [(result[:-1], json.loads(result[-1])) for result in results]
                results = sorted(results, key=lambda x: self._cosine_similarity(query_vector, x[1]), reverse=True)
            else:
                results = [(result[:-1], []) for result in results]
            
            # 对于选科要求查询，过滤掉包含"特招"的结果
            if type == 'subject_requirement':
                filtered_results = []
                for result in results:
                    row = result[0]
                    # 检查选科要求字段是否包含"特招"
                    if row[4] is not None and "特招" not in row[4]:
                        filtered_results.append(result)
                results = filtered_results
            
            # 应用 top_k 限制，确保只返回指定数量的结果
            results = results[:top_k]
            
            # 格式化结果
            formatted_results = []
            for result in results:
                row = result[0]
                if type == 'university_scores':
                    result_str = (
                        f"学校：{row[0]}\t"
                        f"专业：{row[1] if row[1] else '所有专业'}\t"
                        f"年份：{row[2]}\t"
                        f"最低分：{row[3] if row[3] else '暂无数据'}\t"
                        f"最低位次：{row[4] if row[4] else '暂无数据'}\t"
                        f"批次：{row[5] if row[5] else '暂无数据'}\t"
                        f"省份：{province_id_dict[row[6]] if row[6] else '暂无数据'}"
                    )
                elif type == 'subject_requirement':
                    result_str = (
                        f"学校：{row[0]}\t"
                        f"专业：{row[1] if row[1] else '所有专业'}\t"
                        f"年份：{row[2]}\t"
                        f"省份：{province_id_dict[row[3]] if row[3] else '暂无数据'}\t"
                        f"选科要求：{row[4] if row[4] else '暂无数据'}\t"
                    )
                formatted_results.append(result_str)
            return formatted_results
        except Exception as e:
            if type == 'university_scores':
                logger.error(f"查询大学分数线失败: {str(e)}")
            elif type == 'subject_requirement':
                logger.error(f"查询大学选科要求失败: {str(e)}")
            traceback.print_exc()
            return []
        

    def search_combined_info(self, year: str, university: str, major: str = None, province:str = None, other_info: str = None, top_k: int = 10) -> list:
        """
        同时查询大学分数线和选科要求信息，返回合并结果
        """
        try:
            # 查询所有需要的字段
            init_query = """SELECT 
                university_name,
                major_name,
                year,
                min_score,
                min_rank,
                admission_batch,
                admission_province_id,
                subject_requirements,
                vector_vector
            FROM documents_new"""
            
            # 基础查询条件
            conditions = ["1=1"]
            params = []
            
            # 年份过滤
            if year and "无" not in year:
                year_num = re.findall(r'\d+', year)
                if year_num:
                    conditions.append("year = %s")
                    params.append(f"{year_num[0]}")
            
            # 大学名称过滤
            if university and "无" not in university:
                uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                if uni_candidates:
                    conditions.append("({})".format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates])))
                    params.extend([f"%{u}%" for u in uni_candidates])
            
            # 专业名称过滤
            if major and "无" not in major:
                major_candidates = [m.strip() for m in major.split(",") if m.strip()]
                if major_candidates:
                    conditions.append("({})".format(" OR ".join(["major_name LIKE %s" for _ in major_candidates])))
                    params.extend([f"%{m}%" for m in major_candidates])
                    
            # 省份过滤
            if province and "无" not in province:
                conditions.append("admission_province_id = %s")
                params.append(f"{province_name_dict[province]}")
            
            # 构建基础查询
            query = init_query + """
                WHERE {}
            """.format(" AND ".join(conditions))
            
            # 执行基础查询
            self.cur.execute(query, params)
            results = self.cur.fetchall()
            
            # 如果结果为空且存在大学名称，则尝试只使用大学条件进行搜索
            if not results and university and "无" not in university:
                uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                if uni_candidates:
                    query = init_query + """
                    WHERE ({})
                    """.format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates]))
                    self.cur.execute(query, [f"%{u}%" for u in uni_candidates])
                    results = self.cur.fetchall()
            
            # 根据 other_info 使用向量相似度对结果进行排序
            if other_info and results:
                query_vector = self.embeddings.embed_query(other_info)
                results = [(result[:-1], json.loads(result[-1])) for result in results]
                results = sorted(results, key=lambda x: self._cosine_similarity(query_vector, x[1]), reverse=True)
            else:
                results = [(result[:-1], []) for result in results]
            
            # 过滤掉包含"特招"的结果
            filtered_results = []
            for result in results:
                row = result[0]
                # 检查选科要求字段是否包含"特招"
                if row[7] is not None and "特招" not in row[7]:
                    filtered_results.append(result)
            
            # 应用 top_k 限制
            filtered_results = filtered_results[:top_k]
            
            # 格式化结果，同时包含分数线和选科要求信息
            formatted_results = []
            for result in filtered_results:
                row = result[0]
                result_str = (
                    f"学校：{row[0]}\t"
                    f"专业：{row[1] if row[1] else '所有专业'}\t"
                    f"年份：{row[2]}\t"
                    f"最低分：{row[3] if row[3] else '暂无数据'}\t"
                    f"最低位次：{row[4] if row[4] else '暂无数据'}\t"
                    f"批次：{row[5] if row[5] else '暂无数据'}\t"
                    f"省份：{province_id_dict[row[6]] if row[6] else '暂无数据'}\t"
                    f"选科要求：{row[7] if row[7] else '暂无数据'}"
                )
                formatted_results.append(result_str)
            return formatted_results
        
        except Exception as e:
            logger.error(f"同时查询大学分数线和选科要求失败: {str(e)}")
            traceback.print_exc()
            return []