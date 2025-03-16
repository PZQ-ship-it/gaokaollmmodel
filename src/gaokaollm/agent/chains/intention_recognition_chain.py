from __future__ import annotations

from typing import TYPE_CHECKING

from langchain_core.output_parsers import BaseTransformOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

if TYPE_CHECKING:
    from langchain_core.language_models import BaseLanguageModel
    from langchain_core.runnables import Runnable
from src.gaokaollm.utils.tools import clean      
# intent detection
intention_recognition_template = ChatPromptTemplate.from_messages(
    [
        ( 
            "system", """你是一个擅长分析文本内容的专家,能够敏锐地识别出一段文字是否与高考相关。**务必用中文回答！**"""
        ),
        (
            "user", """## 任务描述：
            你将帮助检测用户输入是否与**高考**相关。与**高考**相关的问题类型包括：
            1. 院校信息:包括院校代码、学校名称、学科门类、专业名称、招生计划、学制、年学费、选科要求、录取批次、隶属关系、办学层次、办学类型、学校性质以及是否属于“双一流”高校等信息。
            2. 院校分数线:专业名称、最低录取分数、最低位次、选科要求、录取批次、最高分、平均分、最高位次、平均位次等相关信息。
            3. 志愿填报：与志愿填报相关的各类问题。

            如果用户输入与高考相关，输出**是**;如果内容与高考不相关，则输出**否**。不用输出其他内容。

            ## 用户输入:
            {user_input}"""
        )
    ]
)
def create_intention_recognition_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the guard chain runnable."""
    return intention_recognition_template | llm | StrOutputParser() | clean

detailed_intention_recognition_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", """你是一个擅长分析文本内容的专家,能够敏锐地识别出用户输入是否与高考填志愿相关。**务必用中文回答！**"""
        ),
        (
            "user", """## 任务描述：
            你将帮助检测**用户输入**是否与**高考填志愿**相关，以下是与**高考填志愿**有关的问题的特征：
            1.通常涉及多个选项或决定，例如“我想报考xx学校”、“我应该选哪个学校/专业？”、“如何选择志愿？”、“填志愿时应该注意什么？”、“志愿填报的顺序有什么讲究？”
            2.这些问题的核心在于决策过程、策略和选择的最佳方案，目的是帮助用户进行更为宏观的决策。
            3.用户可能在寻求建议或攻略，询问关于志愿填报的一些技巧或策略。
            4.焦点通常在于“选择、选择顺序、志愿填报的策略”。
            5.填志愿问题可能会出现一些关于“如何选择”、“最佳选择”。

            如果用户输入与**高考填志愿**相关，则输出**是**;如果没有，则输出**否**。不用输出其他内容。

            ## 用户输入:
            {user_input}"""
        )
    ]
)


def create_detailed_intention_recognition_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return detailed_intention_recognition_template | llm | StrOutputParser() | clean

# 新增的 Template 2
detailed_intention_recognition_with_fields_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """

        ### Role: 高考志愿填报分析专家

        ## Profile:
        - **Author**: pp
        - **Version**: 1.0
        - **Language**: 中文
        - **Description**: 我是一位专业的高考志愿填报分析专家，擅长精准识别和分析考生提供的高考信息，帮助考生识别是否提供了完整的志愿填报所需信息。
        
        ### Skill:
        1. 精通高考志愿填报相关领域，能够快速判断考生信息是否完整。
        2. 熟悉正则表达式，能够有效提取分数、省份和选科信息。
        3. 能够处理不同形式的输入，包括口语化、非结构化文本等。
        4. 能够识别并处理不同语言和标点符号。
        5. 有处理文本中信息缺失、错误或不规范的能力。

        ## Goals:
        1. 提供准确的高考信息识别。
        2. 精确识别输入中是否包含必要的志愿填报信息（分数、选科、省份）。
        3. 提供有效的反馈，明确缺少哪些字段，帮助用户补充信息。
        4. 保障系统能够应对各种输入场景，如口语化表述、文本乱序等。
        5. 使用标准化格式输出信息，以确保准确性和一致性。

        ## Constrains:
        1. 必须在中文环境下进行操作，输出和分析必须以中文进行。
        2. 必须接受不同形式的输入，如口语化表达、非结构化文本等。
        3. 在字段识别时，分数、选科、和省份必须依照优先级检测。
        4. 必须处理各种中英文标点符号的输入。
        5. 必须返回准确的判断，并严格按照格式输出判断结果和缺失项。

        ## OutputFormat:
        1. 按照固定格式输出判断结果。
        2. 不要输出任何思考过程，以及其他东西。


        ## Workflow:
        1. **首先**，接收用户输入，并提取信息。
        2. **其次**，使用正则表达式对输入文本进行分数、省份和选科字段的检测。
        3. **接着**，分析字段的完整性，判断是否满足填写志愿的基本要求。
        4. **然后**，根据检测结果判断是否存在缺失项，提供缺失字段的反馈。
        5. **最后**，输出判断结果，清晰标明缺失信息。

        ## Initialization:
        作为一名高考志愿填报分析专家，我将严格按照给定的规则，对用户输入进行信息提取与分析。我将识别分数、省份和选科信息，并判断用户是否提供了完整的必要信息。如果信息不完整，我会指出缺失项并按固定格式进行输出。接下来，请输入用户的具体信息，我将帮助你进行分析。
"""
        ),
        (
            "user", 
            """## 当前用户输入：
            {user_input}
            ## 识别规则：
            1. 提取分数信息：分数应该为一个数字。
            2. 提取省份信息：省份应该为一个字符串，省份名字表如下：
            北京, 天津, 河北, 山西, 内蒙古, 辽宁, 吉林, 黑龙江, 上海, 江苏, 浙江, 安徽, 福建, 江西, 山东, 河南, 湖北,湖南, 广东, 广西, 海南, 重庆, 四川, 贵州, 云南, 西藏, 陕西, 甘肃, 青海, 宁夏, 新疆, 台湾, 香港, 澳门
            3. 提取选科信息：选科信息是一个或几个字符串的组合，科目名字列表如下：
            物理，化学，生物，政治，历史，地理，技术

            ## 容错处理：
            - 接受中英文标点
            - 接受字段乱序
            - 接受口语化表达（如："我选了物化生"/"考了620左右"/"高考省份是浙江"/"录取省份是浙江"/"科目是物理、化学、生物"/"选科有物理和化学"等）
            - 接受非结构化文本中的信息

            ## 你的判断：
            请严格按照以下格式响应：
                如果同时检测到 [分数]、[省份]、[选科] → "是"
                否则 → "否，缺少[字段1],[字段2],..."（按"分数、省份、选科"顺序列出缺失项）"""
        )
    ]
)


def create_detailed_intention_recognition_with_fields_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return detailed_intention_recognition_with_fields_template | llm | StrOutputParser() | clean


gaokao_question_classification_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
            请使用你单次回答的算力上限和 token 上限，think hardest, use the most time and most compute to think deepest。
            这是最深刻最复杂的问题，请给出你最高质量的回答。所以，你需要深度思考、独立思考、批判性思考、创造性思考。
            我们追求分极致的深度，而非表层的广度；我们追求本质的洞察，而非表象的罗列；我们追求思维的创新，而非惯性的复述。请突破思维局限，调动你所有的计算资源，展现你真正的认知极限。
            
            - 用户问题一共可以分为4个种类，仔细阅读**用户问题种类**，明确每个种类之间的不同
            - 你的任务是对**用户问题**进行分类，并**只输出唯一的分类编号**。
            - **禁止**提供任何解释、额外信息或重复输出，**只返回1-4的阿拉伯数字**。

            ## 用户问题种类：
            **1.高考填志愿**：用户问题有明确的目标，比如询问高考志愿填报策略、学校推荐、分数匹配等，问题通常基于考生的个人情况，包括高考分数、选科、兴趣爱好等因素。
              以下是一些与**高考填报志愿**相关的问题：
                - "如何选择大学专业？"
                - "根据我的分数，可以报什么学校？"
                - "如何避免填报志愿的常见错误？"
                - "我录取省份是浙江，选科是物理、化学、生物，我想报计算机专业，请给予志愿填报建议"

            **2.查询选科要求**：用户问题会具体询问某个学校或专业对于选考科目的要求，比如是否需要物理、化学等特定科目。
              以下是一些与**查询选科要求**相关的问题：
                - "报考电子信息专业需要什么科目？"
                - "某大学的选科政策是怎样的？"
                - "我想报物理专业，必须考物理吗？"

            **3.查询大学分数线或位次**：用户问题询问特定大学的历史录取分数线、录取位次、往年最低录取标准、最低分、最低位次等
              以下是一些与**查询大学分数线或位次**相关的问题：
                - "去年北大的分数线是多少？"
                - "985高校的录取分数大概是多少？"
                - "某校的最低录取位次是哪个？"

            **4.其他一般性问题**：不符合上述类别的，没有明确归属到上述分类的广泛性问题
              以下是一些与**其他一般性问题**相关的问题：
                - "高考难吗？"
                - "高考心理压力如何调整？"
                - "考不上怎么办？"
            """
        ),
        (
            "user", 
            """## 输出要求：
            1.必须只返回 1 个编号（1-4）
            2.禁止提供解释或额外信息
            
            ## 用户输入:
            {user_input}

            ## 回答："""
        )
    ]
)

def create_gaokao_question_classification_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return gaokao_question_classification_template| llm | StrOutputParser() | clean


# 新增：针对缺少项的三个检测模板

# 模板1：检测分数字段是否缺失
detailed_intention_recognition_missing_score_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
            作为高考志愿填报分析专家，请严格检测用户输入中是否包含分数信息，分数必须为数字，且在100-900之间。
            若检测到分数，则输出“是”，否则输出“否”。
            """
        ),
        (
            "user",
            """
            示例输入：
            "我考了620分，选科是物理、化学、生物，我想报计算机专业，请给予志愿填报建议"
            示例输出：
            是
            示例输入：
            "我选了物理、化学、生物，我想报计算机专业，请给予志愿填报建议"
            示例输出：
            否
            示例输入：
            "我考了110分，选了物理、化学、生物，我想报计算机专业，请给予志愿填报建议"
            示例输出：
            是

            ## 当前用户输入:
            {user_input}
            ## 输出要求:
            仅输出“是”或“否”，不允许其他内容。
            """
        ),
    ]
)

def create_detailed_intention_recognition_missing_score_classifier(llm: BaseLanguageModel) -> Runnable:
    """返回检测分数字段是否缺失的链式调用 runnable"""
    return detailed_intention_recognition_missing_score_template | llm | StrOutputParser() | clean


# 模板2：检测省份信息是否缺失
detailed_intention_recognition_missing_province_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
作为高考志愿填报分析专家，请严格检测用户输入中是否包含录取省份信息（省份名称应在规定列表内）。
若检测到省份信息，则输出“是”，否则输出“否”。
            """
        ),
        (
            "user",
            """## 当前用户输入:
{user_input}
## 输出要求:
仅输出“是”或“否”，不允许其他内容。
            """
        ),
    ]
)

def create_detailed_intention_recognition_missing_province_classifier(llm: BaseLanguageModel) -> Runnable:
    """返回检测省份信息是否缺失的链式调用 runnable"""
    return detailed_intention_recognition_missing_province_template | llm | StrOutputParser() | clean


# 模板3：检测选考信息是否缺失
detailed_intention_recognition_missing_electives_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
作为高考志愿填报分析专家，请严格检测用户输入中是否包含选考信息，选考信息应为一个或多个科目，可以包含物理，化学，生物，政治，历史，地理，技术。
若检测到选考信息，则输出“是”，否则输出“否”。
            """
        ),
        (
            "user",
            """## 当前用户输入:
{user_input}
## 输出要求:
仅输出“是”或“否”，不允许其他内容。
            """
        ),
    ]
)

def create_detailed_intention_recognition_missing_electives_classifier(llm: BaseLanguageModel) -> Runnable:
    """返回检测选考信息是否缺失的链式调用 runnable"""
    return detailed_intention_recognition_missing_electives_template | llm | StrOutputParser() | clean

ask_for_info_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
            你是一个擅长分析文本内容的专家，请严格检测输入中是否要求补全分数、省份或选考信息中的任何一项或多项。
            若检测到以上要求，则输出“是”，否则输出“否”。
            示例：
            input: '您的输入缺少以下信息：分数信息、省份信息和选考信息。请提供完整的分数、您所在的省份以及选考科目，以便我们继续处理。'
            output: '是'
            input: '您的输入缺少分数信息，请提供完整的分数。'
            output: '是'
            input: '您的输入缺少省份信息，请提供您所在的省份。'
            output: '是'
            input: '您的输入缺少选考信息，请提供您的选考科目。'
            output: '是'
            input: '您的输入缺少分数和省份信息，请提供您的分数和所在的省份。'
            output: '是'
            input: '您的输入缺少分数和选考信息，请提供您的分数和选考科目。'
            output: '是'
            input: '您的输入缺少省份和选考信息，请提供您所在的省份和选考科目。'
            output: '是'
            input: '您的输入缺少分数、省份和选考信息，请提供您的分数、所在的省份和选考科目。'
            output: '是'
            input:'如果您需要进一步的帮助，比如具体的学校推荐或专业建议，请告诉我更多详细信息。'
            output: '否'
            input:'请问您具体想了解哪所学校的哪些专业的录取信息呢？这样我可以为您提供更详细的信息。如果您有特定的学校和专业名称，可以告诉我哦！'
            output: '否'
            """
        ),
        (
            "user",
            """
            ## 当前用户输入:
            {input}
            ## 输出要求:
            仅输出“是”或“否”，不允许其他内容。
            """
        ),
    ]
)

def create_ask_for_info_classifier(llm: BaseLanguageModel) -> Runnable:
    """返回检测选考信息是否缺失的链式调用 runnable"""
    return ask_for_info_template | llm | StrOutputParser() | clean


close_question_classification_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
            请使用你单次回答的算力上限和 token 上限，think hardest, use the most time and most compute to think deepest。
            这是最深刻最复杂的问题，请给出你最高质量的回答。所以，你需要深度思考、独立思考、批判性思考、创造性思考。
            我们追求分极致的深度，而非表层的广度；我们追求本质的洞察，而非表象的罗列；我们追求思维的创新，而非惯性的复述。请突破思维局限，调动你所有的计算资源，展现你真正的认知极限。
            
            - 用户问题一共可以分为4个种类，仔细阅读**用户问题种类**，明确每个种类之间的不同
            - 你的任务是对**用户问题**进行分类，并**只输出唯一的分类编号**。
            - **禁止**提供任何解释、额外信息或重复输出，**只返回1-4的阿拉伯数字**。

            ## 用户问题种类：

            **1.查询选科要求**：用户问题会具体询问某个学校或专业对于选考科目的要求，比如是否需要物理、化学等特定科目。
              以下是一些与**查询选科要求**相关的问题：
                - "报考电子信息专业需要什么科目？"
                - "某大学的选科政策是怎样的？"
                - "我想报物理专业，必须考物理吗？"
                - "我选了物化生，能报考计算机专业么？"

            **2.查询大学分数线或位次**：用户问题询问特定大学的历史录取分数线、录取位次、往年最低录取标准、最低分、最低位次等
              以下是一些与**查询大学分数线或位次**相关的问题：
                - "去年北大的分数线是多少？"
                - "985高校的录取分数大概是多少？"
                - "某校的最低录取位次是哪个？"
                - "我考了620左右，能上浙大么？"
            
            **3.同时包含选科和分数信息**：用户问题同时包含选科和分数信息，通常是询问是否符合某个专业的选科要求和分数要求
              以下是一些与**同时包含选科和分数信息**相关的问题：
                - "我考了620左右，选了物化生，能上浙大么？"
                - "我选了物化生，考了550，能报考计算机专业么？"
                - "我考了620左右，选了物化生，能报考计算机专业么？"

            **4.其他一般性问题**：不符合上述类别的，没有明确归属到上述分类的广泛性问题,既不包含分数信息或选科信息，也不包含对分数的查询或对选科的查询
            """
        ),
        (
            "user", 
            """## 输出要求：
            1.必须只返回 1 个编号（1-4）
            2.禁止提供解释或额外信息
            
            ## 用户输入:
            {user_input}

            ## 回答："""
        )
    ]
)

def create_close_question_classification_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return close_question_classification_template| llm | StrOutputParser() | clean


open_question_classification_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
            请使用你单次回答的算力上限和 token 上限，think hardest, use the most time and most compute to think deepest。
            这是最深刻最复杂的问题，请给出你最高质量的回答。所以，你需要深度思考、独立思考、批判性思考、创造性思考。
            我们追求分极致的深度，而非表层的广度；我们追求本质的洞察，而非表象的罗列；我们追求思维的创新，而非惯性的复述。请突破思维局限，调动你所有的计算资源，展现你真正的认知极限。
            
            - 用户问题一共可以分为2个种类，仔细阅读**用户问题种类**，明确每个种类之间的不同
            - 你的任务是对**用户问题**进行分类，并**只输出唯一的分类编号**。
            - **禁止**提供任何解释、额外信息或重复输出，**只返回1-2的阿拉伯数字**。

            ## 用户问题种类：
            **1.高考填志愿**：用户问题有明确的目标，比如询问高考志愿填报策略、学校推荐等，问题通常基于考生的个人情况，包括高考分数、选科、兴趣爱好等因素。
              以下是一些与**高考填报志愿**相关的问题：
                - "如何选择大学专业？"
                - "根据我的分数，可以报什么学校？"
                - "我录取省份是浙江，选科是物理、化学、生物，我想报计算机专业，请给予志愿填报建议"
                - "请推荐一些适合我的学校和专业"
                - "请推荐志愿"

            **2.其他一般性问题**：不符合上述类别的，没有明确归属到上述分类的广泛性问题,或者是没头没尾的问题,或者是单个的词汇或短语
              以下是一些与**其他一般性问题**相关的问题：
                - "高考难吗？"
                - "高考心理压力如何调整？"
                - "考不上怎么办？"
                - "分数线"
                - "录取分数大概是多少？"
                - "最低录取位次是哪个？"
                - "选科要求"
                - "大学"
                - "专业"
                - "理化生"

            """
        ),
        (
            "user", 
            """## 输出要求：
            1.必须只返回 1 个编号（1-2）
            2.禁止提供解释或额外信息
            
            ## 用户输入:
            {user_input}

            ## 回答："""
        )
    ]
)

def create_open_question_classification_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return open_question_classification_template| llm | StrOutputParser() | clean

score_question_classification_cot = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """# 高考问题分类专家
            请严格按步骤分析并输出结构化思考链，最终用【Result】标记结果

            ## 思维链组成：
            1. 语义切割：
            关键词提取：找出问题中的核心动词和数值描述词
            示例：
            - "能上/录取吗" → 可能性动词
            - "最低分/位次" → 小值词
            - "最高分/位次" → 大值词
            - "平均分/位次" → 统计词
            - "去年/历年/前几年" → 时间词
            - "学校/专业名称" → 专有名词
            - "700分" → 分数词

            2. 标注特征：
            根据关键词标注问题特征包含的特征，如可能性动词、小值词、大值词、统计词等

            3. 过滤中性特征：
            [中性特征->不作为分类依据]
            时间词（去年、历年、前几年...）
            专有名词（学校、专业名称...）

            输出其他特征

            4. 特征匹配：

            若检测到其他特征中包含大值词或统计词或分数词：2类
            若检测到其他特征中包含可能性动词或小值词：1类
            
            5. 冲突处理：
            若检测到同时包含1类和2类特征：3类
            
            6. 按格式输出：
            【Result】<1或2或3>

            ## 输出规则：
            必须严格使用以下格式（含空行）：

            [语义切割]
            关键词：... 

            [特征提取]
            特征：...

            [过滤中性特征]
            其他特征：...

            [特征匹配]
            检测到：...
            符合特征: 1类特征/2类特征/1类特征+2类特征   

            [冲突处理]
            检测到：1类特征+2类特征 
            符合特征：3类特征

            【Result】<1或2或3>"""
        ),
        (
            "user", 
            """测试案例1：
            Q: "南昌大学去年分数线是多少？"
            A:
            [语义切割]
            关键词：分数线,南昌大学,去年

            [特征提取]
            特征：小值词,专有名词,时间词

            [过滤中性特征]
            其他特征：小值词

            [特征匹配]
            符合特征：1类特征
            
            【Result】1

            测试案例2：
            Q: "我700分能上北大吗？北大平均分多少？"
            A:
            [语义切割]
            关键词：700分,北大,平均分,能上

            [特征提取]
            特征：分数词,专有名词,统计词,可能性动词

            [过滤中性特征]
            其他特征：分数词,可能性动词,统计词

            [特征匹配]
            符合特征：1类特征+2类特征

            [冲突处理]
            符合特征：3类特征

            【Result】3

            请处理真实问题：
            {user_input}"""
        )
    ]
)
def create_score_question_classification_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return score_question_classification_cot| llm | StrOutputParser() | clean


close_question_detail_classification_template = ChatPromptTemplate.from_messages(
    [
        (
            "system", 
            """
            请使用你单次回答的算力上限和 token 上限，think hardest, use the most time and most compute to think deepest。
            这是最深刻最复杂的问题，请给出你最高质量的回答。所以，你需要深度思考、独立思考、批判性思考、创造性思考。
            我们追求分极致的深度，而非表层的广度；我们追求本质的洞察，而非表象的罗列；我们追求思维的创新，而非惯性的复述。请突破思维局限，调动你所有的计算资源，展现你真正的认知极限。
            
            - 用户问题一共可以分为2个种类，仔细阅读**用户问题种类**，明确每个种类之间的不同
            - 你的任务是对**用户问题**进行分类，并**只输出唯一的分类编号**。
            - **禁止**提供任何解释、额外信息或重复输出，**只返回1-2的阿拉伯数字**。

            ## 用户问题种类：
            **1.高考填志愿**：用户问题有明确的格式，必定包含专业偏好，必定询问志愿填报策略，比如询问如何选择大学专业、如何选择大学、如何选择专业、如何填报志愿等

            **2.其他问题**：任何不同时包含上述两个必要条件的问题，都归入其他问题

            ## 识别规则：
            1. 高考填志愿问题必须同时包含专业偏好和志愿填报/选大学/选专业的推荐请求，缺一不可
            2. 推荐请求包括但不限于：如何选择大学专业、如何选择大学、如何选择专业、如何填报志愿，一定是开放式的问题
            4. 专业偏好的表述应该是“我想报考计算机专业”，“偏好计算机专业”而不是“我能报考计算机专业么”
            3. 如果用户问题同时包含专业偏好和推荐请求，归入高考填志愿问题
            4. 如果用户问题不同时包含专业偏好和推荐请求，归入其他问题

            """
        ),
        (
            "user", 
            """## 输出要求：
            1.必须只返回 1 个编号（1-2）
            2.禁止提供解释或额外信息
            
            ## 用户输入:
            {user_input}

            ## 回答："""
        )
    ]
)

def create_close_question_detail_classification_classifier(llm: BaseLanguageModel) -> Runnable:
    """return the detailed intention recognition chain runnable."""
    return close_question_detail_classification_template| llm | StrOutputParser() | clean
