# The words used here

| Word | What it means |
|---|---|
| **Token** | a piece of a word. 1,000 tokens are about 700 English words, by rule of thumb |
| **Prompt** | what the model reads before it answers |
| **Reading** | working through the prompt. Others call it prefill |
| **Writing** | producing the answer, token after token. Others call it decode |
| **Position, context** | the place of a token in the conversation; how many of them fit |
| **Window** | one trip through the model. It can check several tokens at once |
| **Draft** | a guess at the next tokens. The window checks it: a wrong one is thrown away, so the text never changes |
| **Draft layer** | a small part of some models, trained to make drafts (MTP) |
| **Draft model** | a small model of its own that makes drafts, such as DFlash |
| **Look-up** | drafts copied from the text so far. Good when a file is written again |
| **Dense model** | every token uses all the weights |
| **Experts** | the weights are in many parts, and a token uses a few of them. "35B-A3B": 35 billion weights, 3 billion used by a token |
| **Attention** | the part that looks back at earlier tokens. The longer the text, the more it costs |
| **Heads, groups of heads** | attention's parallel parts. A group shares its keys and values, so it stays on one card |
| **Recurrent layer** | a part that keeps a summary instead of looking back. It costs the same at any length, and cannot go back |
| **Keys and values, KV** | what attention remembers of each token |
| **Mark** | a copy of the recurrent layers' summary, to come back to |
| **Q8_0, 8 bits** | each weight in one byte. Q4_K: 4 bits. IQ3_S: 3 bits. MXFP4: 4-bit floats, as OpenAI published GPT-OSS |
| **Importance matrix** | a file that says which weights matter most when they are cut to few bits |
| **GGUF** | the file format of the models, from llama.cpp |
| **Kernel** | a program that runs on the card |
| **Same bits** | the result is identical to the last digit, not just close |
| **`dp4a`** | an instruction that multiplies four pairs of bytes at once. The P40 has it, the P100 has not |
| **P2P** | one card writes into another's memory without passing through RAM |
| **tok/s** | tokens per second |
| **Temperature 0** | the model always takes the likeliest word. Used in tests, because the answer repeats |
