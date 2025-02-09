import redis

# 配置 Redis 连接
redis_host = "localhost"  # 请替换为实际的IP地址
redis_port = 6379
redis_password = "gaokaollmmodel2024redis!"

# 连接到 Redis
try:
    client = redis.StrictRedis(
        host=redis_host,
        port=redis_port,
        password=redis_password,
        decode_responses=True
    )
    print("连接到 Redis 成功")
except Exception as e:
    print(f"连接到 Redis 失败: {e}")

# 获取所有键
try:
    keys = client.keys('*')
    if not keys:
        print("Redis 中没有键")
    else:
        print(f"Redis 中的键: {keys}")
except Exception as e:
    print(f"获取键失败: {e}")

# 打印所有键及其对应的值
for key in keys:
    try:
        value = client.get(key)
        print(f"Key: {key}, Value: {value}")
    except Exception as e:
        print(f"获取键 {key} 的值失败: {e}")

# 如果需要查看哈希类型的键
for key in keys:
    try:
        if client.type(key) == 'hash':
            hash_values = client.hgetall(key)
            print(f"Hash Key: {key}, Values: {hash_values}")
    except Exception as e:
        print(f"获取哈希键 {key} 的值失败: {e}")