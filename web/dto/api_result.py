from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Optional


class ResponseCode(Enum):
    SUCCESS = (200, "请求成功")
    BUSINESS_ERROR = (401, "业务错误")
    REQUEST_FORMAT_ERROR = (402, "请求格式错误")
    SYSTEM_ERROR = (500, "系统异常")


# 接口请求返回的数据类
@dataclass
class ApiResponseEntity:
    code: int
    message: str
    data: Optional[Any]


def success(data: Any = None) -> dict:
    return asdict(
        ApiResponseEntity(
            code=ResponseCode.SUCCESS.value[0],
            message=ResponseCode.SUCCESS.value[1],
            data=data
        )
    )


def error(
        code: int = ResponseCode.BUSINESS_ERROR,
        msg: str = ResponseCode.BUSINESS_ERROR.value[1]
) -> dict:
    return asdict(ApiResponseEntity(code, msg, None))
