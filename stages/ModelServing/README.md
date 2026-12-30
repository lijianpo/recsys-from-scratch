# 本地推荐 API

[app.py](app.py) 用 FastAPI 提供接口，[model.py](model.py) 负责原始 ID 转换和推荐结果解释。模型在进程启动时加载一次，所有请求共用一份参数。

## 在仓库根目录运行

```bash
python -m pip install -r stages/ModelServing/requirements.txt
python stages/ModelServing/train.py
python stages/ModelServing/test.py
python stages/ModelServing/run.py --port 8000
```

训练入口复用 [RecSysPipeline](../RecSysPipeline/) 的权重。缺文件时会自动训练。若想重新训练，执行 `python stages/RecSysPipeline/train.py`，然后重启服务。演示服务器只绑定 127.0.0.1。

| 方法 | 路径 | 返回内容 |
| --- | --- | --- |
| GET | [/](http://127.0.0.1:8000/) | 交互页面 |
| GET | [/health](http://127.0.0.1:8000/health) | 运行状态和电影数量 |
| GET | [/catalog](http://127.0.0.1:8000/catalog) | 电影的原始 ID、片名和类型 |
| POST | /recommend | 排序结果、通道来源、历史权重、时间与多样性 |
| GET | [/docs](http://127.0.0.1:8000/docs) | FastAPI 接口说明 |

## 发起一次请求

```bash
curl -s http://127.0.0.1:8000/recommend \
  -H 'Content-Type: application/json' \
  -d '{"user_id":1,"favorites":[1,260,318],"mode":"fusion","relevance":0.92}'
```

- `user_id` 为 MovieLens 用户 ID，默认 1。用户的画像和长期偏好仍来自模型。
- `favorites` 使用原始电影 ID，由早到晚，最多 20 部，不允许重复。省略或传 null 会回放训练段历史并过滤所有已评分电影。传入列表则只把该列表当作近期兴趣和排除集合，空列表表示没有近期历史。
- `mode` 可选 fusion、ItemCF、YoutubeDNN、Next 或 Popular。切换单路时，后续粗排、精排与重排仍然执行。
- `relevance` 是 MMR 的 λ，范围为 0 到 1。数值越高，相关性权重越大。

`movies` 数组按精排名次排列，包含 50 部电影。按 `final_rank` 取非空项并升序排列即可得到最终 20 部。每条结果的 `sources` 记录召回名次，`attention` 和 `history` 一一对应。综合排序分 `score` 同时考虑喜好、历史、粗排名次，和 `like` 的概率含义不同。参数非法时返回 HTTP 422。

本例用于本地演示，不持久化选择。没有接入线上实验流量。
