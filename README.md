# jailbreak_detect
Domain-specific jailbreak detection models trained using custom-written jailbreak prompts which were confirmed to work on leading LLM services

High accuracy and specificity. 99.3% accuracy on domain-related text (0.7% false positive rate). 98% accuracy on jailbreak detection (2% false negative rate).

MLP first-layer with rad kernel SVMs in the second layer. The first layer isn't just a pre-clasifier for the second layer and in many cases can short-circuit and decide on its own, as it contains information in addition to the mutual information between the two layers.

Lightweight enough for CPU inference, achieved P99 latency of 7ms on a single-core CPU Kubernetes instance. The major bottleneck is embedding generation which takes an additional 7ms-20ms.

The training was done using the teacher model Snowflake arctic embedding model. inference uses student model mdbr-leaf-ir. Both are compatible due to MRL.

The embedding models were specifically chosen for their suitability for information retrieval. 

The jailbreak samples were mined from dozens of sources, including known datasets. 24K additional jailbreak samples were created using the learnings from various papers, including "How Johnny Can Persuade LLMs to Jailbreak Themselves" and crescendo attacks. Some additional work was done to classify the types of attacks, including tool poisoning and agent poisoning, as agentic workflows had very recently begun gaining popularity at the time.
