# mini_pretrain.py
from datasets import load_dataset
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoTokenizer,
    Trainer, TrainingArguments, DataCollatorForLanguageModeling
)
from itertools import chain

# ---- 1. Load small dataset ----
ds = load_dataset("wikitext", "wikitext-2-raw-v1")
print(ds)

# ---- 2. Use a small tokenizer (GPT2) ----
tokenizer = AutoTokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # GPT2 has no pad token

block_size = 64  # shorter for 2 GB GPU

# ---- 3. Tokenize dataset ----
def tokenize_function(examples):
    return tokenizer(examples["text"])

tokenized = ds.map(tokenize_function, batched=True, remove_columns=["text"])

# ---- 4. Group into contiguous blocks ----
def group_texts(examples):
    concat = list(chain.from_iterable(examples["input_ids"]))
    total_len = (len(concat) // block_size) * block_size
    input_ids = [concat[i:i+block_size] for i in range(0, total_len, block_size)]
    attention_mask = [[1]*block_size for _ in range(len(input_ids))]
    return {"input_ids": input_ids, "labels": input_ids.copy(), "attention_mask": attention_mask}

lm_ds = tokenized.map(group_texts, batched=True)
print(lm_ds)

# ---- 5. Build a tiny GPT config ----
cfg = AutoConfig.from_pretrained(
    "gpt2",
    n_layer=4, n_head=4, n_embd=256,
    vocab_size=tokenizer.vocab_size,
    bos_token_id=tokenizer.bos_token_id,
    eos_token_id=tokenizer.eos_token_id
)
model = AutoModelForCausalLM.from_config(cfg)

# ---- 6. Prepare Trainer ----
args = TrainingArguments(
    output_dir="tiny_gpt",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=3e-4,
    max_steps=5000,#200,            # very short run
    logging_steps=20,
    #evaluation_strategy=IntervalStrategy.NO,
    fp16=False,
    report_to="none",
    no_cuda=True,  
)

collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=lm_ds["train"],
    data_collator=collator,
)

# ---- 7. Train ----
trainer.train()
model.save_pretrained("tiny_gpt")
tokenizer.save_pretrained("tiny_gpt")

# ---- 8. Test generation ----
prompt = "Once upon a time"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
