from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .attention import EncoderBlock, PositionEncoding
from .encoding import MODEL_ID, REVISION
from .text import LID, SENTIMENT

class CharacterCNN(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Embedding(size, 24, padding_idx=0)
        self.convolution = nn.Conv1d(24, 48, kernel_size=3, padding=1)

    def forward(self, chars):
        flat = chars.flatten(0, 1)
        values = self.convolution(self.embedding(flat).transpose(1, 2)).relu()
        values = values.masked_fill(~flat.ne(0).unsqueeze(1), 0.0)
        return values.amax(-1).unflatten(0, chars.shape[:2])

class ScratchEncoder(nn.Module):
    def __init__(self, vocab, use_chars=False, recurrent=False, dropout=.1):
        super().__init__()
        self.embedding = nn.Embedding(len(vocab["word"]), 128, padding_idx=0)
        self.character = CharacterCNN(len(vocab["char"])) if use_chars else None
        self.char_projection = nn.Linear(48, 128, bias=False) if use_chars else None
        self.dropout = nn.Dropout(dropout)
        self.recurrent = recurrent
        if recurrent:
            self.lstm = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        else:
            self.position = PositionEncoding(128, limit=128)
            self.layers = nn.ModuleList(EncoderBlock(128, 4, 256, dropout) for _ in range(2))

    def forward(self, ids, mask, chars=None):
        values = self.embedding(ids)
        if self.character is not None:
            values = values + self.char_projection(self.character(chars))
        if self.recurrent:
            packed = pack_padded_sequence(self.dropout(values), mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
            tokens, _ = self.lstm(packed)
            values, _ = pad_packed_sequence(tokens, batch_first=True, total_length=ids.size(1))
        else:
            values = self.dropout(self.position(values))
            for layer in self.layers:
                values = layer(values, mask[:, None, None, :])
        values = values.masked_fill(~mask.unsqueeze(-1), 0)
        pooled = values.sum(1) / mask.sum(1, keepdim=True)
        return values, pooled

class XLMEncoder(nn.Module):
    def __init__(self, pretrained=True, local=None, config=None):
        super().__init__()
        from transformers import AutoModel, XLMRobertaConfig, XLMRobertaModel
        if config is not None:
            self.base = XLMRobertaModel(XLMRobertaConfig.from_dict(config), add_pooling_layer=False)
        elif pretrained:
            self.base = AutoModel.from_pretrained(str(local or MODEL_ID), add_pooling_layer=False,
                       **({"local_files_only": True} if local else {"revision": REVISION}))
        else:
            raise ValueError("Supply the saved XLM-R architecture config")

    def forward(self, ids, mask, chars=None):
        values = self.base(input_ids=ids, attention_mask=mask).last_hidden_state
        return values, values[:, 0]

class AnalyzerModel(nn.Module):
    def __init__(self, spec, vocab=None, local=None, xlmr_config=None):
        super().__init__()
        arch = spec["architecture"]
        if arch == "xlmr":
            self.encoder = XLMEncoder(local=local, config=xlmr_config)
            width = self.encoder.base.config.hidden_size
        else:
            self.encoder = ScratchEncoder(vocab, spec["characters"], arch == "bilstm")
            width = 128
        self.lid = nn.Linear(width, len(LID)) if spec["task"] in ("lid", "joint") else None
        self.sentiment = nn.Linear(width, len(SENTIMENT)) if spec["task"] in ("sentiment", "joint") else None

    def forward(self, batch, task):
        tokens, pooled = self.encoder(batch["ids"], batch["mask"], batch["chars"])
        if task == "lid":
            return self.lid(tokens)
        owners = batch["owners"]
        count = batch["sentiment"].numel()
        sums = pooled.new_zeros(count, pooled.shape[-1]).index_add(0, owners, pooled)
        sizes = pooled.new_zeros(count).index_add(0, owners, pooled.new_ones(len(owners)))
        return self.sentiment(sums / sizes[:, None])
