import os


class Config:
    def __init__(self):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 路径
        self.data_dir = os.path.join(base_dir, "data")
        self.label_path = os.path.join(self.data_dir, "labels.txt")
        self.checkpoint_dir = os.path.join(base_dir, "checkpoint")
        self.result_dir = os.path.join(base_dir, "results")

        # 数据
        self.img_height = 64
        self.img_width = 256
        self.max_seq_len = 50

        # 训练
        self.batch_size = 2
        self.epochs = 5
        self.learning_rate = 1e-3

        # 模型
        self.vocab_size = None
        self.d_model = 128
        self.nhead = 2
        self.num_decoder_layers = 1