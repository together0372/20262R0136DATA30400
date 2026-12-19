# Development and model provenance

Codex assisted with code development, refactoring, and verification. Model training and scoring run locally without calls to a hosted LLM. This document describes development assistance and model provenance. It does not establish course approval or replace any required prompt and output records.

## Public models used upstream

The retrieval and pairwise features were computed using public model weights and the supplied course data. The following revisions identify the starting weights.

| Model | Revision | Documented training |
| --- | --- | --- |
| [facebook/contriever-msmarco](https://huggingface.co/facebook/contriever-msmarco) | `abe8c1493371369031bcb1e02acb754cf4e162fa` | [Meta's documentation](https://github.com/facebookresearch/contriever#pre-trained-models) describes Wikipedia and CCNet pretraining followed by MS MARCO fine-tuning. |
| [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) | `233902d25c440f23af6f7d6e94d2946bac0bee0a` | The model card identifies MS MARCO passage ranking as the fine-tuning task. |
| [intfloat/e5-large-v2](https://huggingface.co/intfloat/e5-large-v2) | `f169b11e22de13617baa190a028a32f3493550b6` | [The paper linked by the model card](https://arxiv.org/abs/2212.03533) reports MS MARCO, Natural Questions and NLI fine-tuning. The frozen E5 encoder selects training negatives for the listwise cross-encoder. It does not score test queries in this implementation. |

These sources do not document prior Amazon product fine-tuning. They cannot establish every detail of undisclosed training or each document in pretraining. Subsequent local training used the course data. The raw build fetches missing public weights by revision, then starts the computation with network access disabled in the Hugging Face libraries. Cached reproduction skips the three upstream models.
