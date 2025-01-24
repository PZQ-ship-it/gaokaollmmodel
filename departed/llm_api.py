import time

import requests
import json

API_KEY = "6gDKOsSFkaZ81kpdRJihrJcd"
SECRET_KEY = "kRGamS1X4AnueAh7xbUqU15fWdlzCr1B"
URL = "https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat/ernie-speed-128k?access_token="
def llm_api(user_input):
    url = URL + get_access_token()

    payload = json.dumps({
        "messages": [
            {
                "role": "user",
                "content": user_input
            }
        ]
    })

    headers = {
        'Content-Type': 'application/json'
    }

    response = requests.request("POST", url, headers=headers, data=payload)


    data = json.loads(response.text)
    return data['result']

    # for line in response.iter_lines():
    #     decoded_line = line.decode("UTF-8")
    #     if decoded_line.startswith("data: "):
    #         decoded_line = decoded_line[len("data: "):]
    #         message = json.loads(decoded_line)
    #         yield message['result']


def get_access_token():
    """
    使用 AK，SK 生成鉴权签名（Access Token）
    :return: access_token，或是None(如果错误)
    """
    url = "https://aip.baidubce.com/oauth/2.0/token"
    params = {"grant_type": "client_credentials", "client_id": API_KEY, "client_secret": SECRET_KEY}
    return str(requests.post(url, params=params).json().get("access_token"))


if __name__ == '__main__':
    user_input = "你是谁？"
    print(llm_api(user_input))