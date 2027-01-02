# Makes the tiny encoders of tests/fixtures/embed and what Hugging Face
# Transformers answers for them, which tests/embed.rs checks mimir against.
# Needs torch, transformers and tokenizers. It writes safetensors and JSON
# files next to itself; mimir::model::import makes a .mim file of each.
#
# The models are random, with weights drawn wider than BERT's own so that
# every layer changes the answer.
import json, os
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (BertConfig, BertModel, BertForSequenceClassification, BertTokenizerFast,
                          XLMRobertaConfig, XLMRobertaModel, XLMRobertaForSequenceClassification,
                          PreTrainedTokenizerFast)

here = os.path.dirname(os.path.abspath(__file__))
torch.manual_seed(7)

def widen(m):
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("LayerNorm.weight"):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.3 * torch.randn_like(p))
    return m.eval()

def save(m, name, meta):
    tensors = {k: v.contiguous() for k, v in m.state_dict().items() if "position_ids" not in k}
    save_file(tensors, os.path.join(here, name + ".safetensors"))
    with open(os.path.join(here, name + ".json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)

texts = ["Where is my order?", "How long does shipping take?", "Returns are accepted within 10 days.", "Héllo, WORLD"]
pairs = [("Where is my order?", "Your package ships in 2 days."), ("refund", "Returns are accepted within 10 days."),
         ("How long does shipping take?", "Hello world")]
ref = {}

# BERT with WordPiece.
words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "order", "where", "is", "my", "return", "##s", "##ed",
         "ship", "##ping", "how", "long", "does", "take", "?", ".", ",", "a", "refund", "money", "back", "days", "10",
         "2", "in", "package", "your", "hello", "world", "##ing", "to", "of", "and", "within", "accept", "you", "we"]
with open(os.path.join(here, "vocab.txt"), "w") as f:
    f.write("\n".join(words) + "\n")
tok = BertTokenizerFast(os.path.join(here, "vocab.txt"), do_lower_case=True)
os.remove(os.path.join(here, "vocab.txt"))
cfg = BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                 intermediate_size=64, max_position_embeddings=48, type_vocab_size=2)
bert_meta = {"general.architecture": "bert", "bert.context_length": 48, "bert.embedding_length": 32,
             "bert.feed_forward_length": 64, "bert.block_count": 2, "bert.attention.head_count": 4,
             "bert.attention.layer_norm_epsilon": 1e-12, "bert.token_type_count": 2, "bert.position_offset": 0,
             "tokenizer.ggml.model": "bert", "tokenizer.ggml.tokens": words, "tokenizer.ggml.lowercase": True,
             "tokenizer.ggml.padding_token_id": 0, "tokenizer.ggml.unknown_token_id": 1,
             "tokenizer.ggml.cls_token_id": 2, "tokenizer.ggml.seperator_token_id": 3, "tokenizer.ggml.mask_token_id": 4}

def pooled(out, mask):
    h = out.last_hidden_state
    cls = torch.nn.functional.normalize(h[:, 0], dim=-1)
    m = mask.unsqueeze(-1).float()
    mean = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)
    return cls.tolist(), mean.tolist()

enc = BertModel(cfg, add_pooling_layer=False)
widen(enc)
b = tok(texts, padding=True, return_tensors="pt")
with torch.no_grad():
    cls, mean = pooled(enc(**b), b["attention_mask"])
ref["bert"] = {"ids": [tok(t)["input_ids"] for t in texts], "cls": cls, "mean": mean}
save(enc, "bert", dict(bert_meta, **{"bert.pooling_type": 2, "bert.query_prompt": "query: "}))

rank = BertForSequenceClassification(BertConfig(**cfg.to_dict(), num_labels=1))
widen(rank)
b = tok([q for q, _ in pairs], [p for _, p in pairs], padding=True, return_tensors="pt")
with torch.no_grad():
    scores = rank(**b).logits[:, 0].tolist()
ref["bert_rank"] = {"ids": [tok(q, p)["input_ids"] for q, p in pairs], "scores": scores}
save(rank, "bert_rank", dict(bert_meta, **{"bert.pooling_type": 4}))

# XLM-RoBERTa with a SentencePiece Unigram vocabulary.
pieces = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
for i, p in enumerate(["▁", "▁where", "▁is", "▁my", "▁order", "?", "▁how", "▁long", "▁does", "▁ship", "ping", "▁take",
                       "▁return", "s", "▁are", "▁accept", "ed", "▁with", "in", "▁10", "▁days", ".", "▁h", "é", "llo", ",",
                       "▁W", "OR", "LD", "▁your", "▁package", "▁2", "▁re", "fund", "▁Hello", "▁world", "▁Where", "▁How",
                       "▁Returns", "▁Your", "e", "l", "o", "r", "d", "w", "t", "a", "n", "▁wh", "ere"]):
    pieces.append((p, -1.0 - 0.37 * i % 5 - len(p) * 0.1))
ut = Tokenizer(models.Unigram(pieces, unk_id=3, byte_fallback=False))
ut.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
ut.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> </s> $B </s>",
                                                  special_tokens=[("<s>", 0), ("</s>", 2)])
xtok = PreTrainedTokenizerFast(tokenizer_object=ut, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                               pad_token="<pad>", cls_token="<s>", sep_token="</s>")
xcfg = XLMRobertaConfig(vocab_size=len(pieces), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                        intermediate_size=64, max_position_embeddings=50, type_vocab_size=1, pad_token_id=1,
                        bos_token_id=0, eos_token_id=2)
xlmr_meta = {"general.architecture": "bert", "bert.context_length": 48, "bert.embedding_length": 32,
             "bert.feed_forward_length": 64, "bert.block_count": 2, "bert.attention.head_count": 4,
             "bert.attention.layer_norm_epsilon": 1e-5, "bert.token_type_count": 1, "bert.position_offset": 2,
             "tokenizer.ggml.model": "t5", "tokenizer.ggml.tokens": [p for p, _ in pieces],
             "tokenizer.ggml.scores": [s for _, s in pieces], "tokenizer.ggml.add_space_prefix": True,
             "tokenizer.ggml.padding_token_id": 1, "tokenizer.ggml.unknown_token_id": 3,
             "tokenizer.ggml.cls_token_id": 0, "tokenizer.ggml.seperator_token_id": 2}
xenc = XLMRobertaModel(xcfg)
widen(xenc)
b = xtok(texts, padding=True, return_tensors="pt", return_token_type_ids=False)
with torch.no_grad():
    cls, mean = pooled(xenc(**b), b["attention_mask"])
ref["xlmr"] = {"ids": [xtok(t)["input_ids"] for t in texts], "cls": cls, "mean": mean}
save(xenc, "xlmr", dict(xlmr_meta, **{"bert.pooling_type": 1, "bert.query_prompt": "query: ",
                                      "bert.document_prompt": "passage: "}))

xrank = XLMRobertaForSequenceClassification(XLMRobertaConfig(**xcfg.to_dict(), num_labels=1))
widen(xrank)
b = xtok([q for q, _ in pairs], [p for _, p in pairs], padding=True, return_tensors="pt", return_token_type_ids=False)
with torch.no_grad():
    scores = xrank(**b).logits[:, 0].tolist()
ref["xlmr_rank"] = {"ids": [xtok(q, p)["input_ids"] for q, p in pairs], "scores": scores}
save(xrank, "xlmr_rank", dict(xlmr_meta, **{"bert.pooling_type": 4}))

# Nomic BERT: rotary positions, a SwiGLU feed-forward and no biases. Its
# model code isn't part of Transformers, so the reference is written out
# here as nomic-ai's modeling_hf_nomic_bert.py computes it (post-norm,
# rotate_half rotary with base 1000, y = fc2(fc11(x) * silu(fc12(x)))).
D, H, F, L = 32, 4, 48, 2
hd = D // H
nw = {"embeddings.word_embeddings.weight": torch.randn(len(words) + 6, D) * 0.5,
      "embeddings.token_type_embeddings.weight": torch.randn(2, D) * 0.5,
      "emb_ln.weight": 1 + 0.2 * torch.randn(D), "emb_ln.bias": 0.2 * torch.randn(D)}
for i in range(L):
    p = f"encoder.layers.{i}."
    nw.update({p + "attn.Wqkv.weight": 0.3 * torch.randn(3 * D, D), p + "attn.out_proj.weight": 0.3 * torch.randn(D, D),
               p + "mlp.fc11.weight": 0.3 * torch.randn(F, D), p + "mlp.fc12.weight": 0.3 * torch.randn(F, D),
               p + "mlp.fc2.weight": 0.3 * torch.randn(D, F)})
    for n in ("norm1", "norm2"):
        nw[p + n + ".weight"], nw[p + n + ".bias"] = 1 + 0.2 * torch.randn(D), 0.2 * torch.randn(D)

def nomic(ids, mask):
    ln = lambda x, p: torch.nn.functional.layer_norm(x, (D,), nw[p + ".weight"], nw[p + ".bias"], 1e-12)
    n, S = ids.shape
    x = ln(nw["embeddings.word_embeddings.weight"][ids] + nw["embeddings.token_type_embeddings.weight"][0], "emb_ln")
    inv = 1.0 / (1000 ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.outer(torch.arange(S).float(), inv)
    cos, sin = torch.cat([ang.cos()] * 2, -1), torch.cat([ang.sin()] * 2, -1)
    def rot(t):
        a, b = t.chunk(2, -1)
        return t * cos + torch.cat([-b, a], -1) * sin
    am = mask[:, None, None, :].bool()
    for i in range(L):
        p = f"encoder.layers.{i}."
        q, k, v = (x @ nw[p + "attn.Wqkv.weight"].T).split(D, -1)
        q, k, v = [t.view(n, S, H, hd).transpose(1, 2) for t in (q, k, v)]
        a = torch.nn.functional.scaled_dot_product_attention(rot(q), rot(k), v, attn_mask=am)
        x = ln(x + a.transpose(1, 2).reshape(n, S, D) @ nw[p + "attn.out_proj.weight"].T, p + "norm1")
        h = (x @ nw[p + "mlp.fc11.weight"].T) * torch.nn.functional.silu(x @ nw[p + "mlp.fc12.weight"].T)
        x = ln(x + h @ nw[p + "mlp.fc2.weight"].T, p + "norm2")
    return x

b = tok(texts, padding=True, return_tensors="pt")
with torch.no_grad():
    h = nomic(b["input_ids"], b["attention_mask"])
    m = b["attention_mask"].unsqueeze(-1).float()
    mean = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).tolist()
    cls = torch.nn.functional.normalize(h[:, 0], dim=-1).tolist()
ref["nomic"] = {"ids": [tok(t)["input_ids"] for t in texts], "cls": cls, "mean": mean}
save_file({k: v.contiguous() for k, v in nw.items()}, os.path.join(here, "nomic.safetensors"))
meta = {k.replace("bert.", "nomic-bert.", 1) if k.startswith("bert.") else k: v for k, v in bert_meta.items()}
meta.update({"general.architecture": "nomic-bert", "nomic-bert.feed_forward_length": F, "nomic-bert.rope.freq_base": 1000.0,
             "nomic-bert.query_prompt": "search_query: ", "nomic-bert.document_prompt": "search_document: "})
with open(os.path.join(here, "nomic.json"), "w") as f:
    json.dump(meta, f, indent=1, ensure_ascii=False)

ref["texts"], ref["pairs"] = texts, pairs
with open(os.path.join(here, "ref.json"), "w") as f:
    json.dump(ref, f, indent=1, ensure_ascii=False)
