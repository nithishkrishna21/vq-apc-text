# Imports
import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torch.autograd import Variable
from peft import LoraConfig, get_peft_model

# Load the dataset
ds = load_dataset("dogtooth/default_project_dev_test") # change this accordingly

# Load a pre-trained tokenizer (e.g., GPT-2 tokenizer)
tokenizer = AutoTokenizer.from_pretrained("gpt2") # DO NOT CHANGE

# DO NOT CHANG THE FOLLWING CLASS
from torch.utils.data import random_split, ConcatDataset

class ChunkedSentenceDataset(torch.utils.data.Dataset):
    def __init__(self, data, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []

        # Ensure tokenizer has pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token or self.tokenizer.bos_token

        # Preprocess: tokenize and chunk
        for item in data:
            sentence = item['text']

            tokens = self.tokenizer.encode(
                sentence,
                add_special_tokens=True,
                truncation=False  # No truncation yet
            )

            # Chunk into max_length
            for i in range(0, len(tokens), max_length):
                chunk = tokens[i:i + max_length]

                # Pad if necessary
                if len(chunk) < max_length:
                    chunk += [self.tokenizer.pad_token_id] * (max_length - len(chunk))

                self.samples.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        input_ids = self.samples[idx]
        # attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        return {
            'input_ids': input_ids,
            # 'attention_mask': attention_mask
        }



# YOU CHANGE THE SPLITS ACCORDINGLY
# train_dataset = ChunkedSentenceDataset(ds['dev'], tokenizer, max_length = 64)
# val_dataset = ChunkedSentenceDataset(ds['dev_test'], tokenizer, max_length = 64)
test_dataset = ChunkedSentenceDataset (ds['test'], tokenizer, max_length = 64)

# Create DataLoaders
batch_size = 32
# train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
# val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=True)


# DO NOT CHANGE


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            # nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, attn_mask):
        attn_output, _ = self.attention(x, x, x, attn_mask=attn_mask)
        x = self.norm1(x + self.dropout1(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        return x

def sample_gumbel(shape, eps=1e-20):
  U = torch.rand(shape).cuda()
  return -Variable(torch.log(-torch.log(U + eps) + eps))


def gumbel_softmax_sample(logits, temperature):
  y = logits + sample_gumbel(logits.size())
  return F.softmax(y / temperature, dim=-1)


def gumbel_softmax(logits, temperature):
  """From https://gist.github.com/yzh119/fd2146d2aeb329d067568a493b20172f
  logits: a tensor of shape (*, n_class)
  returns an one-hot vector of shape (*, n_class)
  """
  y = gumbel_softmax_sample(logits, temperature)
  shape = y.size()
  _, ind = y.max(dim=-1)
  y_hard = torch.zeros_like(y).view(-1, shape[-1])
  y_hard.scatter_(1, ind.view(-1, 1), 1)
  y_hard = y_hard.view(*shape)
  return (y_hard - y).detach() + y

class VQLayer(nn.Module):
    def __init__(self, input_size, hidden_size, codebook_size, code_dim, gumbel_temperature):

        super(VQLayer, self).__init__()
        self.with_hiddens = hidden_size > 0

        if self.with_hiddens:
            self.vq_hiddens = nn.Linear(input_size, hidden_size)
            self.relu = nn.ReLU()
            self.vq_logits = nn.Linear(hidden_size, codebook_size)
        else:
            self.vq_logits = nn.Linear(input_size, codebook_size)

        self.gumbel_temperature = gumbel_temperature
        self.codebook_CxE = nn.Linear(codebook_size, code_dim, bias=False)

    def forward(self, inputs, testing=False):
        if self.with_hiddens:
            hiddens = self.relu(self.vq_hiddens(inputs))
            logits = self.vq_logits(hiddens)
        else:
            logits = self.vq_logits(inputs)

        if testing:
            shape = logits.size()
            _, ind = logits.max(dim=-1)
            onehot = torch.zeros_like(logits).view(-1, shape[-1])
            onehot.scatter_(1, ind.view(-1, 1), 1)
            onehot = onehot.view(*shape)
        else:
            onehot = gumbel_softmax(logits, temperature=self.gumbel_temperature)

        codes = self.codebook_CxE(onehot)
        return logits, codes

class TransformerVQModel(nn.Module):

    def __init__(self, vocab_size, embed_dim=512, num_heads=8, ff_dim=768, num_layers=6,
                 vq_layer_indices=None, gumbel_temperature=1.0, vq_hidden_size=0, vq_codebook_size=512,
                 dropout=0.1, label_smoothing=0.1):

        super(TransformerVQModel, self).__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_encoding = PositionalEncoding(embed_dim)

        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)
        ])

        self.vq_layer_indices = set(vq_layer_indices or [])
        self.vq_layers = nn.ModuleDict({
            str(i): VQLayer(embed_dim, vq_hidden_size, vq_codebook_size, embed_dim, gumbel_temperature)
            for i in self.vq_layer_indices
        })

        self.input_dropout = nn.Dropout(dropout)
        self.pre_output_dropout = nn.Dropout(dropout)

        self.output_layer = nn.Linear(embed_dim, vocab_size)
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing, ignore_index=-100)

    def generate_square_subsequent_mask(self, sz):

        mask = torch.triu(torch.ones(sz, sz), diagonal=1).to(dtype=torch.bool)
        mask = mask.masked_fill(mask, float('-inf'))
        return mask

    def forward(self, input_ids, labels=None, testing=False):

        embed = self.token_embedding(input_ids)
        embed = self.positional_encoding(embed)
        embed = self.input_dropout(embed)

        batch_size, seq_len, _ = embed.size()
        attn_mask = self.generate_square_subsequent_mask(seq_len).to(embed.device)

        for i, block in enumerate(self.transformer_blocks):
            embed = block(embed, attn_mask)
            if i in self.vq_layer_indices:
                _, embed = self.vq_layers[str(i)](embed, testing=testing)

        embed = self.pre_output_dropout(embed)
        logits = self.output_layer(embed)  # (batch_size, seq_len, vocab_size)

        if labels is not None:

            # Shift logits and labels for next-token prediction
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            # Flatten for CrossEntropyLoss
            # loss = F.cross_entropy(
            #     shift_logits.view(-1, shift_logits.size(-1)),
            #     shift_labels.view(-1),
            #     ignore_index=-100  # optional: mask padding tokens if used
            # )

            loss = self.loss_fn(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
             )

            return {'logits': logits, 'loss': loss}

        return {'logits': logits}

    def generate(self, start_tokens, max_len):
        self.eval()
        generated = start_tokens

        for _ in range(max_len):
            logits = self.forward(generated, testing=True)
            next_token_logits = logits[:, -1, :]  # (batch_size, vocab_size)
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token), dim=1)

        return generated


base_model = TransformerVQModel(
    vocab_size=len(tokenizer),        # e.g., 30522 for BERT-style tokenizers
    embed_dim=512,
    num_heads=8,
    ff_dim=768,
    num_layers=8,
    vq_layer_indices=[8],           # You can modify this list as needed
    gumbel_temperature=0.1,
    vq_hidden_size=192,                  # 0 means no hidden projection before VQ
    vq_codebook_size=96,
    dropout=0.2,
    label_smoothing=0.1
).to('cpu')

def get_lora_candidates(model):
    candidates = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if not any(x in name for x in ['norm', 'embeddings', 'bias']):
                candidates.append(name)
        if 'attention' in name and hasattr(module, 'weight'):
            candidates.append(name)
    return sorted(list(set(candidates)))

lora_candidates = get_lora_candidates(base_model)

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=lora_candidates,
    lora_dropout=0.15,
    bias="none",
    modules_to_save=["output_layer"],  # Modify based on your model
)

lora_model = get_peft_model(base_model, lora_config)


checkpoint = torch.load('https://drive.google.com/file/d/1mje2KbCsbTodPUopfiSvJhnkzMmzdeQ8/view?usp=sharing', map_location='cpu')
lora_model.load_state_dict(checkpoint, strict = False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lora_model = lora_model.to(device)

# Validation on Test Set
import math

lora_model.eval()
test_loss = 0.0
total_test_tokens = 0
with torch.no_grad():
    # loop = tqdm(test_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Validation]")
    for batch in test_loader:
        input_ids = batch['input_ids'].to(device)

        outputs = lora_model(input_ids=input_ids, labels=input_ids, testing = False)
        loss = outputs['loss']

        num_test_tokens = input_ids.numel()
        test_loss += loss.item() * num_test_tokens
        total_test_tokens += num_test_tokens
        # test_loa.set_postfix(loss=loss.item())

avg_test_loss = test_loss / total_test_tokens
test_ppl = math.exp(avg_test_loss)
print(f"Test Loss: {avg_test_loss:.4f} | Test Perplexity: {test_ppl:.2f}\n")