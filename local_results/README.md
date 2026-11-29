# Yerel deney sonuçları (bizim koşumuz)

Makale **Semantic Energy: Detecting LLM Hallucination Beyond Entropy** yöntemi, yerel 4-bit qwen3:8b (Ollama + llama.cpp) ile. Bunlar makalenin sonuçları **değildir**. Soru sayısı çok az olduğundan yöntemler hakkında sonuç çıkarılamaz; etiketler yerel hakem modelinden gelir.

## qwen3-8b_triviaqa_20

20 soru, 200 cevap; doğru oranı %49.0

| Yöntem | n | AUROC | AUPR | FPR@95 |
|---|---|---|---|---|
| Semantic Energy (yazar notebook'u) | 20 | 81.8 | 87.4 | 55.6 |
| Semantic Entropy (yazar notebook'u) | 20 | 79.8 | 89.3 | 88.9 |
| Energy, küme ortalaması | 20 | 66.7 | 66.6 | 77.8 |
| Entropy, uzunluğa göre normalize | 20 | 78.8 | 86.3 | 66.7 |
| Ort. log-olasılık, kümelemesiz (ilk örnek) | 20 | 78.0 | 84.6 | 70.0 |
| Yalnız küme büyüklüğü (logit yok) | 20 | 81.3 | 86.3 | 66.7 |
| Entropy, küme frekansından (olasılık yok) | 20 | 77.8 | 84.6 | 66.7 |
| Energy, kümelemesiz (ilk örnek) | 20 | 86.0 | 87.0 | 40.0 |
| Olasılık, kümelemesiz (ilk örnek) | 20 | 86.0 | 83.8 | 40.0 |
