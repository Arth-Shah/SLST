from .imports import *
from .win_tranformer_encoder import *
from .fronted import SincConv, Conv2DBlock_S, Frontend_S
from .positional_encoding import PositionalAggregator1D
from .pooling import SequencePooling
from .grl import GradientReversal


# -------------------------------
# Rawformer Classifier (Wavelet-FAN)
# -------------------------------
class RawformerClassifierWavelet(nn.Module):
    def __init__(self, C: int, n_encoder: int, transformer_hidden: int, num_classes: int):
        super().__init__()
        self.encoders = nn.Sequential(OrderedDict([
            (f"encoder{i}", TransformerEncoderLayerWaveletFAN(
                d_model=C, n_head=8, ffn_hidden=transformer_hidden))
            for i in range(n_encoder)
        ]))
        self.seq_pool = SequencePooling(d_model=C)
        self.fc = nn.Linear(C, num_classes)

    def forward(self, x, return_embedding=False):
        x = self.encoders(x)
        embedding = self.seq_pool(x)
        logits = self.fc(embedding)
        if return_embedding:
            return embedding, logits

        return logits



class Rawformer_S(nn.Module):
    def __init__(self, device, transformer_hidden=64, sample_rate=16000, num_model_classes=24, num_language_classes=8, grl_lambda=1):
        super().__init__()

        # 1. Shared front end
        self.front_end = Frontend_S(sinc_kernel_size=128,sample_rate=sample_rate,device=device)

        # 2. Shared positional encoding
        self.positional_embedding = PositionalAggregator1D(max_C=64,max_ft=23 * 16,device=device)

        # 3. Separate model detector
        self.model_classifier = RawformerClassifierWavelet(C=64, n_encoder=2, transformer_hidden=transformer_hidden, num_classes=num_model_classes)

        # 4. Separate language detector
        self.language_classifier = RawformerClassifierWavelet(C=64, n_encoder=2, transformer_hidden=transformer_hidden, num_classes=num_language_classes)

        # 5. GRL
        self.grl = GradientReversal(lambda_ = grl_lambda)

        self.to(device)

    def forward(self, x, return_embedding=False):
        # Shared feature extraction
        x = self.front_end(x)
        x = self.positional_embedding(x)
        
        # Model prediction
        if return_embedding:
            model_embedding, model_logits = self.model_classifier(x, return_embedding=True)
            language_embedding, language_logits = self.language_classifier(self.grl(x), return_embedding=True)    # <--- GRL 

            return (model_embedding, model_logits, language_embedding, language_logits) 
        
        model_logits = self.model_classifier(x)
        language_logits = self.language_classifier(self.grl(x)) # <--- GRL 

        return model_logits, language_logits