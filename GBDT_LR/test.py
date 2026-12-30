"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import lightgbm as lgb
import torch
from sklearn.metrics import roc_auc_score

from data import TREE_FEATURES, load_data
from model import LR, NUM_LEAVES, NUM_TREES
from train import GBDT_PATH, MODEL_PATH, evaluate, make_input


def main():
    _, _, test, feature_sizes = load_data()

    # 加载训练好的模型
    gbdt = lgb.Booster(model_file=GBDT_PATH)
    model = LR(feature_sizes + [NUM_LEAVES] * NUM_TREES)
    model.load_state_dict(torch.load(MODEL_PATH))

    # 1. 整体效果
    gbdt_auc = roc_auc_score(test["like"], gbdt.predict(test[TREE_FEATURES]))
    print(f"测试集 AUC(只用 GBDT): {gbdt_auc:.4f}")
    print(f"测试集 AUC(GBDT + LR): {evaluate(model, *make_input(gbdt, test)):.4f}")

    # 2. 精排示例:取一个用户在测试集里的 10 部电影,按预测分数从高到低排列
    user = test["user_id"].iloc[0]
    movies = test[test["user_id"] == user].head(10).copy()
    x, _ = make_input(gbdt, movies)
    with torch.no_grad():
        movies["prob"] = torch.sigmoid(model(x)).numpy()

    print("\n一个用户的电影精排结果:")
    for _, row in movies.sort_values("prob", ascending=False).iterrows():
        print(f"预测喜欢 {row['prob']:.2f} | 真实评分 {row['rating']} | {row['title']}")


if __name__ == "__main__":
    main()
