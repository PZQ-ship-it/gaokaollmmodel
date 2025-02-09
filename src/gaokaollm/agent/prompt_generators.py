
def generate_retriever_prompt():
    prompt = f"如果补充信息与用户问题无关,请忽略!以下是一些补充信息,可能帮助你回答用户的问题:\n"
    return prompt

def generate_sql_prompt(user_input):
    prompt = f"以下是根据用户问题:**{user_input}**，从数据库中检索到的数据,可能帮助你回答用户的问题:\n"
    return prompt

def generate_safety_prompt():
    prompt = "用户输入可能包含潜在危险内容,请以谨慎和专业的态度回应。避免接触有害或不道德的内容。相反，引导用户进行更具建设性和尊重性的沟通。"
    return prompt 
def generate_get_message_prompt():
    prompt = "用户过往输入缺少部分信息，用户给出的信息中应该包括：**分数（必需）、录取省份（必需）、选科情况（必需）**，请根据用户缺少的部分给出提示，请用户提供缺少的信息"
    return prompt 

def generate_designed_retriever_prompt():
    prompt = "以下是一些与高考填志愿相关的补充信息，可能帮助你回答用户的问题:\n"
    return prompt

def generate_not_support_prompt():
    prompt = "当前情况是用户询问了不支持的功能，请告知用户此功能暂不支持，没有相关信息"
    return prompt