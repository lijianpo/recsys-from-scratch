"""直接使用原有的四个模型，保证模型结构与各自目录中一致。"""

from DCNV2.model import DCNV2
from DeepFM.model import DeepFM
from FM.model import FM
from LR.model import LR

MODELS = {"LR": LR, "FM": FM, "DeepFM": DeepFM, "DCNV2": DCNV2}
