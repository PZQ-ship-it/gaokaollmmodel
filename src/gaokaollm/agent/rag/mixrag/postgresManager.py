import sys
import os
import re
import psycopg2
import json
from src.gaokaollm.model.embedding_model import CustomEmbeddings
from src.gaokaollm.utils.tools import postgres_column_translation 

def validate_subjects(subject_req: str, user_subjects: list[str]) -> bool:
    sr = subject_req.strip()
    # print(f"[DEBUG] Original: '{subject_req}', Stripped: '{sr}'")

    if sr == "" or sr == "不限":
        # print("[DEBUG] Subject requirements are empty or unlimited.")
        return True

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
        if not any(o in user_subjects for o in opts):
            # print(f"[DEBUG] None of '{opts}' present in user_subjects.")
            return False

    # print("[DEBUG] Subject requirements satisfied.")
    return True

class DatabaseManager:
    def __init__(self, dbname, user, password, host):
        self.conn = psycopg2.connect(
            dbname=dbname,
            user=user,
            password=password,
            host=host
        )
        self.cur = self.conn.cursor()
        self.embeddings = CustomEmbeddings()

    def search_with_filters(self, year, province, score, query_texts, subjects=None, top_k=30):
        # 1. 构造查询范围：min_score 在 [score-25, score+15]
        query_vectors = [(self.embeddings.embed_query(query_text), weight) for query_text, weight in query_texts]
        query = """
        SELECT id, year, province_id, university_code, university_name, major_name, min_score, min_rank, subject_requirements, 
               admission_batch, subjection, level, university_type, nature, double_first_class, college985, college211, 
               city_name, website, admission_province_id, vector_vector
        FROM documents_new
        WHERE year = %s AND admission_province_id = %s AND min_score >= %s - 25 AND min_score <= %s + 15;
        """
        self.cur.execute(query, (year, province, score, score))
        results = self.cur.fetchall()
        # 转换向量列为浮点数组
        results = [(r[:-1], json.loads(r[-1])) for r in results]
    
        # 2. 按科目信息过滤
        if subjects:
            filtered = []
            for r in results:
                req = r[0][8] or ""
                if validate_subjects(req, subjects):
                    filtered.append(r)
            results = filtered
    
        # 3. 计算相似度
        scored_results = []
        for r in results:
            total_sim = sum(self._cosine_similarity(query_vector, r[1]) * weight for query_vector, weight in query_vectors)
            scored_results.append((r[0], total_sim))
    
        # 4. 分段
        chong_list = []
        wen_list = []
        bao_list = []
        for row, sim in scored_results:
            min_score_val = row[6]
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
            formatted = {
                "year": r[0][1],
                "province_id": r[0][2],
                "university_code": r[0][3],
                "university_name": r[0][4],
                "major_name": r[0][5],
                "min_score": r[0][6],
                "min_rank": r[0][7],
                "subject_requirements": r[0][8],
                "admission_batch": r[0][9],
                "subjection": r[0][10],
                "level": r[0][11],
                "university_type": r[0][12],
                "nature": r[0][13],
                "double_first_class": "是" if r[0][14] else "否",
                "college985": "是" if r[0][15] else "否",
                "college211": "是" if r[0][16] else "否",
                "city_name": r[0][17],
                "website": r[0][18],
                "admission_province_id": r[0][19]
            }
            formatted_results.append(formatted)
        return [self._format_result_string(fr) for fr in formatted_results]

    def _format_result_string(self, result):
        return ', '.join([f"{postgres_column_translation[k]}:{v}" for k, v in result.items()])

    def close(self):
        self.cur.close()
        self.conn.close()