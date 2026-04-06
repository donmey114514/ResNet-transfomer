class Vocab:
    def __init__(self, label_path=None):
        # 特殊符号
        self.token_to_id = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3,
        }

        self.id_to_token = {0: "<pad>", 1: "<bos>", 2: "<eos>", 3: "<unk>"}

        if label_path:
            self.build_from_labels(label_path)

    def build_from_labels(self, label_path):
        token_set = set()

        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue

                _, formula = parts
                tokens = formula.strip().split()

                for tok in tokens:
                    token_set.add(tok)

        # 排序保证稳定
        token_list = sorted(list(token_set))

        for tok in token_list:
            if tok not in self.token_to_id:
                idx = len(self.token_to_id)
                self.token_to_id[tok] = idx
                self.id_to_token[idx] = tok

    def encode(self, tokens):
        return [self.token_to_id.get(tok, self.token_to_id["<unk>"]) for tok in tokens]

    def decode(self, ids):
        return [self.id_to_token.get(i, "<unk>") for i in ids]

    def tokenize(self, text):
        return text.strip().split()

    def detokenize(self, tokens):
        return " ".join(tokens)

    def encode_text(self, text):
        tokens = self.tokenize(text)
        return self.encode(tokens)

    def decode_ids(self, ids):
        tokens = self.decode(ids)
        return self.detokenize(tokens)

    @property
    def vocab_size(self):
        return len(self.token_to_id)