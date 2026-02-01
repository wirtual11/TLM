
from xml.parsers.expat import model
import torch
from datasets import load_dataset
from transformers import AutoTokenizer
import torch.nn as nn
from tqdm import tqdm
import wandb

tokenizer = AutoTokenizer.from_pretrained("gpt2")

def prepare_dataset():
    tokenizer.pad_token = tokenizer.eos_token
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

    def tokenize_function(examples):
        return tokenizer(examples["text"], truncation=True, padding="max_length", max_length=512, return_tensors="pt")
    
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=dataset["train"].column_names)
    tokenized_datasets.set_format("torch")
    
    return tokenized_datasets

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim, num_heads)

        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim)
        )
   
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.ln1(x + self.dropout(attn_output))
        ff_output = self.ff(x)
        x = self.ln2(x + self.dropout(ff_output))
        return x
    
class SmallLLM(nn.Module):
    def __init__(self, vocab_size, embed_dim=256, num_heads=8,   num_layers=6, ff_dim=1024, max_seq_len=512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Parameter(torch.randn(max_seq_len, embed_dim))
        self.transdformer_blocks = nn.ModuleList([
               TransformerBlock(embed_dim, num_heads, ff_dim)  for _ in range(num_layers)
        ])
        self.fc = nn.Linear(embed_dim, vocab_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        seq_len = x.size(1)
        x = self.token_embedding(x) + self.position_embedding[:seq_len, :]
        x = self.dropout(x)
        for block in self.transdformer_blocks:
            x = block(x)
        return self.fc(x) 

class TrainingConfig:
    def __init__(self):
        self.learning_rate = 3e-4
        self.batch_size = 32
        self.epochs = 10
        self.warmup_steps = 1000
        self.max_grad_norm = 1.0
        self.device = "cuda" if torch.cuda.is_available() else "cpu"


def train_model(model, train_loader, config):
    # Initialize wandb for tracking
    wandb.init(project="small-llm-training")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=config.epochs
    )
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(config.epochs):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config.epochs}')

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(config.device)
            labels = input_ids.clone()

            # Forward pass
            outputs = model(input_ids)

            # Calculate loss
            loss = criterion(outputs.view(-1, outputs.size(-1)), labels.view(-1))
            total_loss += loss.item()

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()

def create_data_loader(dataset, config):  
    return torch.utils.data.DataLoader(  dataset,  batch_size=config.batch_size,  shuffle=True  )

def main():
    # Initialize config
    config = TrainingConfig()

    # Prepare dataset

    dataset = prepare_dataset()

    train_loader = create_data_loader(dataset['train'], config)

    # Initialize model

    model = SmallLLM(vocab_size=tokenizer.vocab_size,  embed_dim=256,  num_heads=8,  num_layers=6)

    # Train model

    train_model(model, train_loader, config)

if __name__ == "__main__":
    main()