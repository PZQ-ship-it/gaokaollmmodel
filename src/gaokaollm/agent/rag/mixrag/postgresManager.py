import sys
import os
import re
import psycopg2
import json
import random
import traceback
import logging
import numpy as np

from src.gaokaollm.utils.tools import province_name_dict, province_id_dict,postgres_column_translation,validate_subjects 
from src.gaokaollm.agent.config.settings import MYSQL_DB, MYSQL_HOST, MYSQL_PASSWORD, MYSQL_PORT, MYSQL_USER,POSTGRES_PASSWORD,POSTGRES_HOST,POSTGRES_DB,POSTGRES_USER
from src.gaokaollm.utils.timer import time_this, time_block, global_timer  # 添加计时工具


logger = logging.getLogger(__name__)

class DatabaseManager:
    def __init__(self, dbname=POSTGRES_DB, user=POSTGRES_USER, password=POSTGRES_PASSWORD, host=POSTGRES_HOST):
        self.conn = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host
        )
        self.cur = self.conn.cursor()
        from src.gaokaollm.model.embedding_model import CustomEmbeddings
        self.embeddings = CustomEmbeddings()

    @time_this("search_with_filters")
    def search_with_filters(self, year, province, score, query_texts, subjects=None, top_k=30):
        # 如果 query_texts 为 None，则赋值为空列表，避免后续报错
        if query_texts is None or query_texts == "" or query_texts == "无" or query_texts == []:
            query_texts = []
            
        # 计时：查询向量嵌入计算
        with time_block("search_with_filters_embed_query"):
            query_vectors = []
            if query_texts:
                query_vectors = [(self.embeddings.embed_query(query_text), weight) for query_text, weight in query_texts]
            fused_query_vector = self._merge_weighted_query_vectors(query_vectors)
            candidate_limit = self._get_candidate_limit(top_k)
        
        # 计时：数据库查询执行
        with time_block("search_with_filters_db_query"):
            if fused_query_vector is not None:
                query = """
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id,
                       (vector_vector <=> %s::vector) AS vector_distance
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s
                AND min_score BETWEEN %s - 25 AND %s + 15
                ORDER BY vector_distance
                LIMIT %s;
                """
                self.cur.execute(query, (fused_query_vector, year, province, score, score, candidate_limit))
            else:
                query = """
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s
                AND min_score BETWEEN %s - 25 AND %s + 15;
                """
                self.cur.execute(query, (year, province, score, score))
            results = self.cur.fetchall()
        
        # 计时：科目过滤
        with time_block("search_with_filters_data_filtering"):
            if fused_query_vector is not None:
                results = [(r[:-1], 1.0 - float(r[-1]) if r[-1] is not None else 0.0) for r in results]
            else:
                results = [(r, 0.0) for r in results]
            
            # 按科目信息过滤
            if subjects:
                filtered = []
                for r in results:
                    req = r[0][6] or ""
                    if validate_subjects(req, subjects):
                        filtered.append(r)
                results = filtered
        
        # 计时：相似度计算
        with time_block("search_with_filters_similarity_calc"):
            scored_results = []
            if not query_vectors:
                random.shuffle(results)
                scored_results = [(r[0], 0, None) for r in results]
            else:
                scored_results = [(r[0], float(r[1]), None) for r in results]
        
        # 计时：结果分类和排序
        with time_block("search_with_filters_categorize_sort"):
            result_groups = {
                "可冲击": [],
                "较稳妥": [],
                "可保底": []
            }
            
            for row, sim, _ in scored_results:
                min_score_val = int(row[4])
                if score < min_score_val <= score + 15:
                    result_groups["可冲击"].append((row, sim))
                elif score - 5 < min_score_val <= score:
                    result_groups["较稳妥"].append((row, sim))
                elif score - 25 < min_score_val <= score - 5:
                    result_groups["可保底"].append((row, sim))
        
        # 计时：结果格式化
        with time_block("search_with_filters_format_results"):
            final_results = {}
            for category, items in result_groups.items():
                items.sort(key=lambda x: x[1], reverse=True)
                final_results[category] = self._format_results([(r, []) for r, _ in items[:top_k]])
        
        return final_results
    
    @time_this("search_without_segmentation")
    def search_without_segmentation(self, year, province, score, query_texts, subjects=None, top_k=30):
        """
        与 search_with_filters 类似，但不进行分层处理，而是返回整体排序后的前 top_k 条记录。
        """
        # 计时：预处理
        with time_block("search_without_segmentation_preprocess"):
            if query_texts in [None, "", "无", []]:
                query_texts = []
                    
            # 根据 score 选择查询条件
            if score > 500:
                query_condition = "min_score >= %s - 50"
            else:
                query_condition = "min_score < %s+ 100"
        
        # 计时：查询向量嵌入计算
        with time_block("search_without_segmentation_embed_query"):
            if query_texts:
                query_vectors = [(self.embeddings.embed_query(query_text), weight) for query_text, weight in query_texts]
            else:
                query_vectors = []
            fused_query_vector = self._merge_weighted_query_vectors(query_vectors)
            candidate_limit = self._get_candidate_limit(top_k)
        
        # 计时：数据库查询执行
        with time_block("search_without_segmentation_db_query"):
            if fused_query_vector is not None:
                query = f"""
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id,
                       (vector_vector <=> %s::vector) AS vector_distance
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s AND {query_condition}
                ORDER BY vector_distance
                LIMIT %s;
                """
                self.cur.execute(query, (fused_query_vector, year, province, score, candidate_limit))
            else:
                query = f"""
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s AND {query_condition};
                """
                self.cur.execute(query, (year, province, score))
            results = self.cur.fetchall()
        
        # 计时：科目过滤
        with time_block("search_without_segmentation_data_filtering"):
            if fused_query_vector is not None:
                results = [(r[:-1], 1.0 - float(r[-1]) if r[-1] is not None else 0.0) for r in results]
            else:
                results = [(r, 0.0) for r in results]
        
            if subjects:
                filtered = []
                for r in results:
                    req = r[0][6] or ""
                    if validate_subjects(req, subjects):
                        filtered.append(r)
                results = filtered
        
        # 计时：相似度计算
        with time_block("search_without_segmentation_similarity_calc"):
            scored_results = []
            if not query_vectors:
                random.shuffle(results)
                scored_results = [(r[0], 0) for r in results]
            else:
                scored_results = [(r[0], float(r[1])) for r in results]
        
        # 计时：结果排序和格式化
        with time_block("search_without_segmentation_sort_format"):
            scored_results.sort(key=lambda x: x[1], reverse=True)
            formatted_results = self._format_results([(r, []) for r, _ in scored_results[:top_k]])
            
        return formatted_results
    
    @time_this("search_with_filters_vectorized")
    def search_with_filters_vectorized(self, year, province, score, vectorized_query_texts, subjects=None, top_k=30):
        """优化版本：接受已经计算好的向量，避免重复计算嵌入向量"""
        # 如果 vectorized_query_texts 为 None，则赋值为空列表
        if vectorized_query_texts is None or vectorized_query_texts == []:
            print("警告：vectorized_query_texts 为空，只执行关键词过滤而不使用向量相似度")
            vectorized_query_texts = []
        fused_query_vector = self._merge_weighted_query_vectors(vectorized_query_texts)
        candidate_limit = self._get_candidate_limit(top_k)
        
        # 计时：数据库查询执行
        with time_block("search_with_filters_db_query"):
            if fused_query_vector is not None:
                query = """
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id,
                       (vector_vector <=> %s::vector) AS vector_distance
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s
                AND min_score BETWEEN %s - 25 AND %s + 15
                ORDER BY vector_distance
                LIMIT %s;
                """
                self.cur.execute(query, (fused_query_vector, year, province, score, score, candidate_limit))
            else:
                query = """
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s
                AND min_score BETWEEN %s - 25 AND %s + 15;
                """
                self.cur.execute(query, (year, province, score, score))
            results = self.cur.fetchall()
        
        # 计时：科目过滤
        with time_block("search_with_filters_data_filtering"):
            if fused_query_vector is not None:
                results = [(r[:-1], 1.0 - float(r[-1]) if r[-1] is not None else 0.0) for r in results]
            else:
                results = [(r, 0.0) for r in results]
            
            # 按科目信息过滤
            if subjects:
                filtered = []
                for r in results:
                    req = r[0][6] or ""
                    if validate_subjects(req, subjects):
                        filtered.append(r)
                results = filtered
        
        # 计时：相似度计算 - 使用已预计算的向量，如果没有向量则随机排序
        with time_block("search_with_filters_similarity_calc"):
            scored_results = []
            if not vectorized_query_texts:
                random.shuffle(results)
                scored_results = [(r[0], 0, None) for r in results]
            else:
                scored_results = [(r[0], float(r[1]), None) for r in results]
        
        # 剩余代码与原函数相同：分类、排序和格式化
        with time_block("search_with_filters_categorize_sort"):
            result_groups = {
                "可冲击": [],
                "较稳妥": [],
                "可保底": []
            }
            
            for row, sim, _ in scored_results:
                min_score_val = int(row[4])
                if score < min_score_val <= score + 15:
                    result_groups["可冲击"].append((row, sim))
                elif score - 5 < min_score_val <= score:
                    result_groups["较稳妥"].append((row, sim))
                elif score - 25 < min_score_val <= score - 5:
                    result_groups["可保底"].append((row, sim))
        
        with time_block("search_with_filters_format_results"):
            final_results = {}
            for category, items in result_groups.items():
                items.sort(key=lambda x: x[1], reverse=True)
                final_results[category] = self._format_results([(r, []) for r, _ in items[:top_k]])
        
        return final_results
    
    @time_this("search_without_segmentation_vectorized")
    def search_without_segmentation_vectorized(self, year, province, score, vectorized_query_texts, subjects=None, top_k=30):
        """优化版本：接受已经计算好的向量，避免重复计算嵌入向量"""
        # 如果 vectorized_query_texts 为 None，则赋值为空列表
        if vectorized_query_texts is None or vectorized_query_texts == []:
            print("警告：vectorized_query_texts 为空，只执行关键词过滤而不使用向量相似度")
            vectorized_query_texts = []
        
        # 计时：预处理
        with time_block("search_without_segmentation_preprocess"):
            # 设置合理的分数范围限制
            min_score_limit = max(0, score - 30)  # 避免负数分数
            max_score_limit = score + 30  # 设置上限
            fused_query_vector = self._merge_weighted_query_vectors(vectorized_query_texts)
            candidate_limit = self._get_candidate_limit(top_k)
        
        # 计时：数据库查询执行
        with time_block("search_without_segmentation_db_query"):
            if fused_query_vector is not None:
                query = """
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id,
                       (vector_vector <=> %s::vector) AS vector_distance
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s
                AND min_score BETWEEN %s AND %s
                ORDER BY vector_distance
                LIMIT %s;
                """
                self.cur.execute(query, (fused_query_vector, year, province, min_score_limit, max_score_limit, candidate_limit))
            else:
                query = """
                SELECT year, province_id, university_name, major_name, min_score, min_rank, subject_requirements,
                       admission_batch, level, double_first_class, college985, college211,
                       city_name, admission_province_id
                FROM documents_new
                WHERE year = %s AND admission_province_id = %s
                AND min_score BETWEEN %s AND %s
                LIMIT 1000;
                """
                self.cur.execute(query, (year, province, min_score_limit, max_score_limit))
            results = self.cur.fetchall()
        
        # 计时：科目过滤
        with time_block("search_without_segmentation_data_filtering"):
            if fused_query_vector is not None:
                results = [(r[:-1], 1.0 - float(r[-1]) if r[-1] is not None else 0.0) for r in results]
            else:
                results = [(r, 0.0) for r in results]
        
            if subjects:
                filtered = []
                for r in results:
                    req = r[0][6] or ""
                    if validate_subjects(req, subjects):
                        filtered.append(r)
                results = filtered
        
        # 计时：相似度计算 - 如果向量为空则随机排序
        with time_block("search_without_segmentation_similarity_calc"):
            scored_results = []
            if not vectorized_query_texts:
                random.shuffle(results)
                scored_results = [(r[0], 0) for r in results]
            else:
                scored_results = [(r[0], float(r[1])) for r in results]
        
        # 计时：结果排序和格式化
        with time_block("search_without_segmentation_sort_format"):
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

    def _merge_weighted_query_vectors(self, query_vector_pairs):
        """将多查询向量按权重融合为单向量，以便使用 pgvector 原生索引排序。"""
        if not query_vector_pairs:
            return None

        merged = None
        dim = None
        for vector, weight in query_vector_pairs:
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            if vec.size == 0:
                continue
            if dim is None:
                dim = vec.shape[0]
                merged = np.zeros(dim, dtype=np.float32)
            if vec.shape[0] != dim:
                continue

            norm = np.linalg.norm(vec)
            if norm > 0:
                merged += (vec / norm) * float(weight)

        if merged is None:
            return None

        merged_norm = np.linalg.norm(merged)
        if merged_norm > 0:
            merged = merged / merged_norm
        return merged.tolist()

    def _get_candidate_limit(self, top_k: int, multiplier: int = 30, min_limit: int = 300, max_limit: int = 5000) -> int:
        return min(max(top_k * multiplier, min_limit), max_limit)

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
        
    @time_this("search_university_scores_subject_requirement_criteria_vectorized")
    def search_university_scores_subject_requirement_criteria_vectorized(self, year: str, university: str, 
                                                                      vectorized_query_texts: list, 
                                                                      major: str = None, province: str = None, 
                                                                      top_k: int = 10, type: str = '') -> list:
        """
        使用预计算向量查询大学分数线和选科要求
        
        Args:
            vectorized_query_texts: 列表，每项为 (vector, weight) 元组
            其他参数与原函数相同
        """
        try:
            fused_query_vector = self._merge_weighted_query_vectors(vectorized_query_texts)
            candidate_limit = self._get_candidate_limit(top_k, multiplier=20, min_limit=200)

            if type == 'university_scores':
                select_fields = """
                    university_name,
                    major_name,
                    year,
                    min_score,
                    min_rank,
                    admission_batch,
                    admission_province_id
                """
            elif type == 'subject_requirement':
                select_fields = """
                    university_name,
                    major_name,
                    year,
                    admission_province_id,
                    subject_requirements
                """

            vector_distance_field = ", (vector_vector <=> %s::vector) AS vector_distance" if fused_query_vector is not None else ""
            order_limit_clause = " ORDER BY vector_distance LIMIT %s" if fused_query_vector is not None else ""

            def execute_with_optional_vector_order(where_clause: str, where_params: list):
                query = f"SELECT {select_fields}{vector_distance_field} FROM documents_new WHERE {where_clause}{order_limit_clause}"
                if fused_query_vector is not None:
                    query_params = [fused_query_vector] + where_params + [candidate_limit]
                else:
                    query_params = where_params
                self.cur.execute(query, query_params)
                return self.cur.fetchall()
            
            # 基础查询条件
            conditions = ["1=1"]
            params = []
            
            # 年份过滤：提取数字后进行匹配
            if year and "无" not in year:
                year_num = re.findall(r'\d+', year)
                if year_num:
                    conditions.append("year = %s")
                    params.append(f"{year_num[0]}")
            
            # 如果既没有大学名称也没有专业名称，就至少需要一个进行查询
            has_university = university and "无" not in university
            has_major = major and "无" not in major
            
            # 检查是否至少有一个查询条件（大学或专业）
            if not (has_university or has_major):
                return ["请至少提供大学名称或专业名称进行查询。"]
            
            # 大学名称过滤：支持英文逗号分隔多个候选值，组合为 OR 条件
            if has_university:
                uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                if uni_candidates:
                    conditions.append("({})".format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates])))
                    params.extend([f"%{u}%" for u in uni_candidates])
            
            # 专业名称过滤：支持英文逗号分隔多个候选值，组合为 OR 条件
            if has_major:
                major_candidates = [m.strip() for m in major.split(",") if m.strip()]
                if major_candidates:
                    conditions.append("({})".format(" OR ".join(["major_name LIKE %s" for _ in major_candidates])))
                    params.extend([f"%{m}%" for m in major_candidates])
                    
            # 省份过滤，使用固定映射转换
            if province and "无" not in province:
                conditions.append("admission_province_id = %s")
                params.append(f"{province_name_dict[province]}")
            
            # 执行基础查询
            results = execute_with_optional_vector_order(" AND ".join(conditions), params)
            
            # 如果结果为空，尝试回退查询策略
            if not results:
                # 策略1：只使用大学名称查询（如果提供了大学名称）
                if has_university:
                    uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                    if uni_candidates:
                        uni_where = "({})".format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates]))
                        results = execute_with_optional_vector_order(uni_where, [f"%{u}%" for u in uni_candidates])
                
                # 策略2：如果仍然没有结果且提供了专业名称，只用专业名称查询
                if not results and has_major:
                    major_candidates = [m.strip() for m in major.split(",") if m.strip()]
                    if major_candidates:
                        major_where = "({})".format(" OR ".join(["major_name LIKE %s" for _ in major_candidates]))
                        results = execute_with_optional_vector_order(major_where, [f"%{m}%" for m in major_candidates])

            # 已由数据库排序，兼容统一结构
            if fused_query_vector is not None and results:
                results = [(result[:-1], []) for result in results]
            else:
                results = [(result, []) for result in results]
            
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
            
            # 如果没有结果，给出友好提示
            if not formatted_results:
                search_subject = f"大学'{university}'" if has_university else ""
                search_subject += " 和 " if has_university and has_major else ""
                search_subject += f"专业'{major}'" if has_major else ""
                
                if type == 'university_scores':
                    formatted_results.append(f"未找到{search_subject}的分数线信息，请尝试调整查询条件。")
                elif type == 'subject_requirement':
                    formatted_results.append(f"未找到{search_subject}的选科要求信息，请尝试调整查询条件。")
                
            return formatted_results
        except Exception as e:
            if type == 'university_scores':
                logger.error(f"查询大学分数线失败: {str(e)}")
            elif type == 'subject_requirement':
                logger.error(f"查询大学选科要求失败: {str(e)}")
            traceback.print_exc()
            return []
    
    @time_this("search_combined_info_vectorized")
    def search_combined_info_vectorized(self, year: str, university: str, vectorized_query_texts: list,
                                      major: str = None, province: str = None, top_k: int = 10) -> list:
        """
        使用预计算向量同时查询大学分数线和选科要求信息
        
        Args:
            vectorized_query_texts: 列表，每项为 (vector, weight) 元组
            其他参数与原函数相同
        """
        try:
            fused_query_vector = self._merge_weighted_query_vectors(vectorized_query_texts)
            candidate_limit = self._get_candidate_limit(top_k, multiplier=20, min_limit=200)

            # 查询所有需要的字段
            select_fields = """
                university_name,
                major_name,
                year,
                min_score,
                min_rank,
                admission_batch,
                admission_province_id,
                subject_requirements
            """

            vector_distance_field = ", (vector_vector <=> %s::vector) AS vector_distance" if fused_query_vector is not None else ""
            order_limit_clause = " ORDER BY vector_distance LIMIT %s" if fused_query_vector is not None else ""

            def execute_with_optional_vector_order(where_clause: str, where_params: list):
                query = f"SELECT {select_fields}{vector_distance_field} FROM documents_new WHERE {where_clause}{order_limit_clause}"
                if fused_query_vector is not None:
                    query_params = [fused_query_vector] + where_params + [candidate_limit]
                else:
                    query_params = where_params
                self.cur.execute(query, query_params)
                return self.cur.fetchall()
            
            # 基础查询条件
            conditions = ["1=1"]
            params = []
            
            # 年份过滤
            if year and "无" not in year:
                year_num = re.findall(r'\d+', year)
                if year_num:
                    conditions.append("year = %s")
                    params.append(f"{year_num[0]}")
            
            # 检查是否至少提供了大学或专业信息
            has_university = university and "无" not in university
            has_major = major and "无" not in major
            
            if not (has_university or has_major):
                return ["请至少提供大学名称或专业名称进行查询。"]
            
            # 大学名称过滤
            if has_university:
                uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                if uni_candidates:
                    conditions.append("({})".format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates])))
                    params.extend([f"%{u}%" for u in uni_candidates])
            
            # 专业名称过滤
            if has_major:
                major_candidates = [m.strip() for m in major.split(",") if m.strip()]
                if major_candidates:
                    conditions.append("({})".format(" OR ".join(["major_name LIKE %s" for _ in major_candidates])))
                    params.extend([f"%{m}%" for m in major_candidates])
                    
            # 省份过滤
            if province and "无" not in province:
                conditions.append("admission_province_id = %s")
                params.append(f"{province_name_dict[province]}")
            
            # 执行基础查询
            results = execute_with_optional_vector_order(" AND ".join(conditions), params)
            
            # 如果结果为空，尝试回退查询策略
            if not results:
                # 策略1：只使用大学名称查询（如果提供了大学名称）
                if has_university:
                    uni_candidates = [u.strip() for u in university.split(",") if u.strip()]
                    if uni_candidates:
                        uni_where = "({})".format(" OR ".join(["university_name LIKE %s" for _ in uni_candidates]))
                        results = execute_with_optional_vector_order(uni_where, [f"%{u}%" for u in uni_candidates])
                
                # 策略2：如果仍然没有结果且提供了专业名称，只用专业名称查询
                if not results and has_major:
                    major_candidates = [m.strip() for m in major.split(",") if m.strip()]
                    if major_candidates:
                        major_where = "({})".format(" OR ".join(["major_name LIKE %s" for _ in major_candidates]))
                        results = execute_with_optional_vector_order(major_where, [f"%{m}%" for m in major_candidates])

            # 已由数据库排序，兼容统一结构
            if fused_query_vector is not None and results:
                results = [(result[:-1], []) for result in results]
            else:
                results = [(result, []) for result in results]
            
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
                
            # 如果没有结果，给出友好提示
            if not formatted_results:
                search_subject = f"大学'{university}'" if has_university else ""
                search_subject += " 和 " if has_university and has_major else ""
                search_subject += f"专业'{major}'" if has_major else ""
                
                formatted_results.append(f"未找到{search_subject}的综合信息，请尝试调整查询条件。")
                
            return formatted_results
        
        except Exception as e:
            logger.error(f"同时查询大学分数线和选科要求失败: {str(e)}")
            traceback.print_exc()
            return []
    
    # 添加包装方法支持向量化搜索
    def search_university_scores_vectorized(self, year: str, university: str, vectorized_query_texts: list,
                                          major: str = None, province:str = None, top_k: int = 10) -> list:
        """向量化版本的大学分数线搜索"""
        return self.search_university_scores_subject_requirement_criteria_vectorized(
            year, university, vectorized_query_texts, major, province, top_k, "university_scores")
    
    def search_subject_requirement_vectorized(self, year: str, university: str, vectorized_query_texts: list,
                                           major: str = None, province:str = None, top_k: int = 10) -> list:
        """向量化版本的选科要求搜索"""
        return self.search_university_scores_subject_requirement_criteria_vectorized(
            year, university, vectorized_query_texts, major, province, top_k, "subject_requirement")