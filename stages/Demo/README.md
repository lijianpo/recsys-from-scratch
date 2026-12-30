# 选片室

用 [完整推荐链路](../RecSysPipeline/) 实时给电影打分。页面使用原生 HTML、CSS 和 JavaScript，无需安装前端构建工具。

## 在仓库根目录运行

```bash
python -m pip install -r stages/Demo/requirements.txt
python stages/Demo/run.py
```

打开 [选片室](http://127.0.0.1:8000/)。首次启动会自动训练缺失的完整链路权重。端口占用时可用 `python stages/Demo/run.py --port 8080`。服务和页面由同一进程提供，停止时按 Ctrl+C。

## 做一次小实验

1. 默认使用用户 1，手动设置三部近期喜欢的电影。输入英文片名或原始电影 ID 可以添加电影，点击已选项即可移除。历史长度上限为 20，加入第 21 部时移除最早的一部。
2. 依次切换 ItemCF、YoutubeDNN 和四路融合。点一行电影，看它在哪些通道出现过，分别排第几。
3. 选择精排查看 50 部候选，选择重排查看 20 部最终结果。箭头表示从精排到重排的名次变化。调低 λ，观察前 20 部的多样性。
4. 点击“载入原历史”使用用户训练段内的记录。“清空”只清除近期输入，长期用户偏好仍然存在。
5. 历史注意力来自候选与历史电影的类型相似度，只解释精排中的近期兴趣项。它不能解释整个网络的因果关系。

页面源码从 [index.html](web/index.html) 和 [app.js](web/app.js) 的 `update` 函数读起。接口见 [ModelServing](../ModelServing/)。已有权重时运行 `python stages/Demo/test.py`，它会检查页面资源和 λ 的两个边界。
