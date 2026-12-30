"""比较相同学生模型在有无教师时的表现。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from DeepFM.model import DeepFM
from stages.Distillation.model import train_student
from stages.common import save, seed_everything
from stages.common.data import MovieLens
from stages.common.ranking import fit, predict


def main():
    seed_everything()
    data = MovieLens()
    train = data.examples(data.train)  # [N, 6]，[N]
    teacher = DeepFM(data.sizes)
    fit(teacher, train, data.examples(data.valid))
    logits = predict(teacher, train[0])  # [N] 教师的原始分数
    save(
        "Distillation",
        {
            "teacher": teacher.state_dict(),
            "baseline": train_student(data.sizes, train, logits, 0),
            "student": train_student(data.sizes, train, logits, 0.7),
        },
    )


if __name__ == "__main__":
    main()
