import torch

class Tokenizer():
    def __init__(self, max_len, pad_value, vocab, vocab_size, nlp):
        self.max_len = max_len
        self.pad_value = pad_value
        self.vocab = vocab
        self._vocab_size = vocab_size
        self.nlp = nlp
        
    @property
    def vocab_size(self):
        return self._vocab_size    
    
    def _tokenize(self, text):
        return [
            token.lemma_.lower()
            for token in self.nlp(text)
            if not token.is_punct and not token.is_stop
        ]
        
    def _encode(self, tokens):
        return [self.vocab.get(t, self.vocab["<unk>"]) for t in tokens]
    
    def _pad(self, seq):
        seq = seq[:self.max_len]
        return seq + [self.pad_value] * (self.max_len - len(seq))

    def process(self, text):
        tokens = self._tokenize(text)
        encoded_tokens = self._encode(tokens)
        padded = self._pad(encoded_tokens)
        return torch.tensor(padded).unsqueeze(0)