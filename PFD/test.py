"""第 4 步:在测试集上评估训练好的模型。运行:python test.py(先运行 train.py)"""
import torch

from data import PRIVILEGED, load_data, to_tensors
from model import Student, Teacher
from train import evaluate


def main():
    _, _, test, feature_sizes = load_data()
    x, p, y = to_tensors(test)

    # 1. 两个学生:结构相同,只有训练方式不同
    for name, text in (("student_alone", "学生(自己学)"), ("student_distilled", "学生(跟老师学)")):
        student = Student(feature_sizes)
        student.load_state_dict(torch.load(f"{name}.pt"))
        print(f"测试集 {text} AUC: {evaluate(student, (x,), y):.4f}")

    # 2. 老师:用了优势特征,线上不能用,只作参考
    teacher = Teacher(feature_sizes, len(PRIVILEGED))
    teacher.load_state_dict(torch.load("teacher.pt"))
    print(f"测试集 老师(线上不可用)AUC: {evaluate(teacher, (x, p), y):.4f}")

    # 3. 精排示例:取一个用户在测试集里的 10 部电影,按学生的分数从高到低排列
    user = test["user_id"].iloc[0]
    movies = test[test["user_id"] == user].head(10).copy()
    with torch.no_grad():
        movies["prob"] = torch.sigmoid(student(to_tensors(movies)[0])).numpy()
    print("\n一个用户的电影排序结果:")
    for _, row in movies.sort_values("prob", ascending=False).iterrows():
        print(f"预测喜欢 {row['prob']:.2f} | 真实评分 {row['rating']} | {row['title']}")


if __name__ == "__main__":
    main()
