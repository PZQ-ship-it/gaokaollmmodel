import os
import pickle
from src.gaokaollm.agent.config.settings import SCHOOL_FILE_PATH, MAJOR_FILE_PATH

class EntityManager:
    _instance = None  # 单例模式

    def __new__(cls):
        if not cls._instance:
            cls._instance = super().__new__(cls)
            cls._instance.init_system()
        return cls._instance

    def init_system(self):
        # 使用集合作为简单的 hash 查找容器
        self.schools = set()
        self.majors = set()

        # 文件修改时间记录，用于判断是否需要重新加载
        self.school_mtime = 0
        self.major_mtime = 0

        # 初次加载
        self._load_all()

    def _load_all(self):
        """加载或更新数据"""
        # 检查学校数据文件
        school_file = SCHOOL_FILE_PATH
        if os.path.exists(school_file):
            current_school_mtime = os.path.getmtime(school_file)
            if current_school_mtime > self.school_mtime:
                self.schools = self._load_with_cache(school_file)
                self.school_mtime = current_school_mtime
        else:
            print(f"学校数据文件不存在：{school_file}")

        # 检查专业数据文件
        major_file = MAJOR_FILE_PATH
        if os.path.exists(major_file):
            current_major_mtime = os.path.getmtime(major_file)
            if current_major_mtime > self.major_mtime:
                self.majors = self._load_with_cache(major_file)
                self.major_mtime = current_major_mtime
        else:
            print(f"专业数据文件不存在：{major_file}")

    def _load_with_cache(self, filename):
        """
        将文件内容按空格分割为多个词，并转换为集合后缓存。
        如果缓存文件存在且有效，则直接加载缓存数据。
        """
        cache_file = f"{filename}.cache"
    
        # 判断缓存是否有效
        if os.path.exists(cache_file) and os.path.getmtime(cache_file) > os.path.getmtime(filename):
            with open(cache_file, 'rb') as f:
                data_set = pickle.load(f)
            return data_set
    
        # 读取原始数据，使用空格分割
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
            print(content)
            data_set = {token for token in content.split() if token}
            print(data_set)
    
        # 添加调试语句，检查分割后的结果
        # print(f"加载文件 {filename} 的内容：")
        for token in data_set:
            print(token)
    
        # 保存缓存
        with open(cache_file, 'wb') as f:
            pickle.dump(data_set, f)
    
        return data_set

    # ...existing code...
    
    def school_exists(self, school: str) -> bool:
        """
        检查学校名称是否在数据中，
        如果传入的字符串包含多个大学名称（用英文逗号隔开），
        挨个查找，只要有一个存在则返回 True，否则返回 False。
        """
        if not school:
            return False
        # 分割输入串，去掉首尾空格
        candidates = [s.strip() for s in school.split(',') if s.strip()]
        for candidate in candidates:
            if candidate in self.schools:
                return True
        return False

    def major_exists(self, major: str) -> bool:
        """
        采用模糊匹配检查专业名称，
        如果传入的字符串包含多个专业名称（用英文逗号隔开），
        挨个查找，只要有一个匹配则返回 True，否则返回 False。
        """
        if not major:
            return False
        candidates = [m.strip() for m in major.split(',') if m.strip()]
        for candidate in candidates:
            for m in self.majors:
                if candidate in m:
                    return True
        return False
    
    # ...existing code...