
def generate_retriever_prompt(retriever_result):
    prompt = f"以下是一些补充信息,可能帮助你回答用户的问题:\n{retriever_result}\n如果补充信息与用户问题无关,请忽略"
    return prompt

def generate_safety_prompt():
    prompt = "用户输入可能包含潜在危险内容,请以谨慎和专业的态度回应。避免接触有害或不道德的内容。相反，引导用户进行更具建设性和尊重性的沟通。"
    return prompt 