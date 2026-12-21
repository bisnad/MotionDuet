import torch
import torch.nn as nn
import torch.nn.functional as nnF
import math

config = {
    "mocap_dim": 168,
    "embed_dim": 256,
    "num_heads": 4,
    "num_encoder_layers": 3,
    "num_decoder_layers": 3,
    "ff_dim": 1024,
    "dropout_p": 0.1,
    "mdn_num_mixtures": 20,
    "cross_attn_temperature": 3.0,
    "pos_encoding_max_length": 74,  # seq_input_length + seq_output_length (as in training)
    "device": "cuda",
    "weights_path": ""
}

class PositionalEncoding(nn.Module):
    def __init__(self, dim_model, dropout_p, max_len):
        super().__init__()
        self.dropout = nn.Dropout(dropout_p)
        pos_encoding = torch.zeros(max_len, dim_model)
        positions_list = torch.arange(0, max_len, dtype=torch.float).view(-1, 1)
        division_term = torch.exp(torch.arange(0, dim_model, 2).float() * (-math.log(10000.0)) / dim_model)
        pos_encoding[:, 0::2] = torch.sin(positions_list * division_term)
        pos_encoding[:, 1::2] = torch.cos(positions_list * division_term)
        self.register_buffer("pos_encoding", pos_encoding.unsqueeze(0))

    def forward(self, token_embedding):
        return self.dropout(token_embedding + self.pos_encoding[:, :token_embedding.size(1), :])

class MDNLayer(nn.Module):
    def __init__(self, hidden_dim, out_dim, num_mixtures=5):
        super().__init__()
        self.num_mixtures = num_mixtures
        self.out_dim = out_dim
        self.pi_head = nn.Linear(hidden_dim, num_mixtures)
        self.mu_head = nn.Linear(hidden_dim, num_mixtures * out_dim)
        self.sigma_head = nn.Linear(hidden_dim, num_mixtures * out_dim)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        log_pi = nnF.log_softmax(self.pi_head(x), dim=-1)
        mu = self.mu_head(x).view(batch_size, seq_len, self.num_mixtures, self.out_dim)
        sigma = self.sigma_head(x).view(batch_size, seq_len, self.num_mixtures, self.out_dim)
        sigma = nnF.elu(sigma) + 1.0 + 1e-6
        return log_pi, mu, sigma

class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, cross_attn_temp=1.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn_temp = cross_attn_temp

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal=False, memory_is_causal=False, **kwargs):
        tgt2 = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask)[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        scaled_query = tgt / self.cross_attn_temp
        tgt2 = self.multihead_attn(scaled_query, memory, memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = self.norm3(tgt + self.dropout3(tgt2))
        return tgt

class TransformerTranslationMDN(nn.Module):
    def __init__(self, motion_dim, embed_dim, num_heads, num_encoder_layers, num_decoder_layers,
                 ff_dim, dropout_p, pos_encoding_max_length, num_mixtures=5, cross_attn_temp=1.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.leader2embed = nn.Linear(motion_dim, embed_dim)
        self.follower2embed = nn.Linear(motion_dim, embed_dim)
        # max_len * 2, exactly as in the training script (the buffer is part of the state dict)
        self.positional_encoder = PositionalEncoding(embed_dim, dropout_p, pos_encoding_max_length * 2)

        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim,
                                                   dropout=dropout_p, activation="gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = CustomTransformerDecoderLayer(embed_dim, num_heads, ff_dim, dropout_p, cross_attn_temp)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.mdn = MDNLayer(embed_dim, motion_dim, num_mixtures)

    def forward(self, leader_data, follower_data, return_sequence=False):
        S = leader_data.size(1)
        T = follower_data.size(1)
        src_mask = nn.Transformer.generate_square_subsequent_mask(S, device=leader_data.device)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(T, device=follower_data.device)
        memory_mask = nn.Transformer.generate_square_subsequent_mask(T, device=follower_data.device) if S == T else None

        leader_emb = self.positional_encoder(self.leader2embed(leader_data) * math.sqrt(self.embed_dim))
        follower_emb = self.positional_encoder(self.follower2embed(follower_data) * math.sqrt(self.embed_dim))

        memory = self.encoder(leader_emb, mask=src_mask)
        decoder_out = self.decoder(follower_emb, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)
        log_pi, mu, sigma = self.mdn(decoder_out)

        if return_sequence:
            return log_pi, mu, sigma
        return log_pi[:, -1:, :], mu[:, -1:, :, :], sigma[:, -1:, :, :]

def createModel(config):
    model = TransformerTranslationMDN(
        motion_dim=config["mocap_dim"],
        embed_dim=config["embed_dim"],
        num_heads=config["num_heads"],
        num_encoder_layers=config["num_encoder_layers"],
        num_decoder_layers=config["num_decoder_layers"],
        ff_dim=config["ff_dim"],
        dropout_p=config["dropout_p"],
        pos_encoding_max_length=config["pos_encoding_max_length"],
        num_mixtures=config["mdn_num_mixtures"],
        cross_attn_temp=config["cross_attn_temperature"]
    ).to(config["device"])

    if config["weights_path"] != "":
        state = torch.load(config["weights_path"], map_location=torch.device(config["device"]))
        model.load_state_dict(state)

    model.eval()
    return model