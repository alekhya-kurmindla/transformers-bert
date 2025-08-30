import torch
from transformers import AutoTokenizer, AutoModel
from bertviz import head_view
import numpy as np

# Load pre-trained model and tokenizer
model_name = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name, output_attentions=True)

# Input sentence
sentence = "Transformers are amazing!"

# Tokenize input
print("=== TOKENIZATION ===")
inputs = tokenizer(sentence, return_tensors='pt')
print(f"Input tokens: {tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])}")
print(f"Input IDs: {inputs['input_ids']}")
print(f"Attention mask: {inputs['attention_mask']}")
print(f"Token type IDs: {inputs.get('token_type_ids', 'None')}")
print()

# Forward pass through model
print("=== FORWARD PASS ===")
with torch.no_grad():
    outputs = model(**inputs)

# Extract hidden states and attentions
hidden_states = outputs.last_hidden_state
attentions = outputs.attentions

print("=== TENSOR SHAPES ===")
print(f"Input IDs shape: {inputs['input_ids'].shape}")
print(f"Hidden states shape: {hidden_states.shape}")  # [batch_size, seq_length, hidden_dim]
print(f"Number of attention layers: {len(attentions)}")
for i, attention in enumerate(attentions):
    print(f"Layer {i} attention shape: {attention.shape}")  # [batch_size, num_heads, seq_length, seq_length]
print()

# Document data flow
print("=== DATA FLOW ===")
print("1. Input sentence tokenized into subword tokens")
print("2. Tokens converted to numerical IDs")
print("3. Input passed through embedding layer")
print("4. Forward pass through 12 transformer layers")
print("5. Each layer produces hidden states and attention weights")
print("6. Final hidden states and all attention weights returned")
print()

# Visualize attention
print("=== ATTENTION VISUALIZATION ===")
print("Preparing attention visualization...")

# Convert tokens for visualization
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])

# Prepare attention data for BertViz
attention_data = []
for layer_idx in range(len(attentions)):
    layer_attention = attentions[layer_idx][0]  # Remove batch dimension
    attention_data.append(layer_attention.detach().numpy())

attention_data = np.array(attention_data)

# Visualize using BertViz (this will open in browser)
try:
    head_view(attention_data, tokens)
    print("Attention visualization opened in browser")
except Exception as e:
    print(f"Visualization error: {e}")
    print("You can manually view attention patterns by examining the attention tensors")

# Additional analysis
print("\n=== ADDITIONAL ANALYSIS ===")
print(f"Vocabulary size: {tokenizer.vocab_size}")
print(f"Hidden dimension: {model.config.hidden_size}")
print(f"Number of attention heads: {model.config.num_attention_heads}")
print(f"Number of layers: {model.config.num_hidden_layers}")

# Show sample attention patterns
print(f"\nSample attention from first head, first layer:")
sample_attention = attentions[0][0, 0]  # First layer, first head, batch 0
print("Attention weights (rows=query, columns=key):")
for i, token in enumerate(tokens):
    print(f"{token:>12}: {sample_attention[i].detach().numpy().round(3)}")